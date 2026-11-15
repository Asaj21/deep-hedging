# File: src/hedging.py — replace entire file
"""
Hedging P&L accounting, the hedging network, risk measures and the training loop.

hedge_pnl()        NumPy P&L for any array of holdings (used by benchmarks; tested in Phase 0)
hedge_pnl_torch()  identical accounting in PyTorch, so autodiff can trace through it
HedgeNet           the neural network: state -> hedge ratio, same weights every day
run_network()      rolls the network through time along each path, returns holdings and P&L
entropic_risk()    training loss: (1/lambda) * log E[exp(-lambda * PnL)]
cvar()             reporting metric: average loss in the worst (1 - alpha) of outcomes
train_network()    the training loop: Adam on the entropic risk, best-validation weights kept
"""

import copy
import math

import numpy as np
import torch
import torch.nn as nn

from src.pricing import black76_price, black76_delta
from src.simulate import SEED, simulate_gbm_paths


# ---------------------------------------------------------------------------
# P&L accounting
# ---------------------------------------------------------------------------

def hedge_pnl(paths, holdings, payoff, cost=0.0, premium=0.0, liquidate_at_expiry=True):
    """
    Terminal P&L of a short option hedged with futures (NumPy).

    paths     array (n_paths, n_steps + 1): futures prices, column 0 = today
    holdings  array (n_paths, n_steps): futures held from step t to step t+1
    payoff    array (n_paths,): option payoff at expiry (what the short pays out)
    cost      proportional transaction cost (0.001 = 10 basis points of notional)
    premium   option premium received at time 0
    liquidate_at_expiry  if True, also pay the cost of closing the hedge at expiry

    PnL = premium - payoff + sum(delta_t * (F_{t+1} - F_t)) - sum(c * |delta_t - delta_{t-1}| * F_t)
    The position before day 0 is zero, so the first trade (buying the initial hedge) is costed.
    Interest rate is zero in the hedging simulations, so no financing terms appear.
    """
    paths = np.asarray(paths, dtype=float)
    holdings = np.asarray(holdings, dtype=float)
    n_paths, n_points = paths.shape
    n_steps = n_points - 1
    if holdings.shape != (n_paths, n_steps):
        raise ValueError(
            f"holdings must have shape {(n_paths, n_steps)}, got {holdings.shape}"
        )

    price_changes = np.diff(paths, axis=1)
    hedge_gains = np.sum(holdings * price_changes, axis=1)

    previous = np.concatenate([np.zeros((n_paths, 1)), holdings[:, :-1]], axis=1)
    trades = holdings - previous
    trading_costs = cost * np.sum(np.abs(trades) * paths[:, :-1], axis=1)
    if liquidate_at_expiry:
        trading_costs = trading_costs + cost * np.abs(holdings[:, -1]) * paths[:, -1]

    return premium - payoff + hedge_gains - trading_costs


def hedge_pnl_torch(paths, holdings, payoff, cost=0.0, premium=0.0, liquidate_at_expiry=True):
    """Exactly the same accounting as hedge_pnl, written in PyTorch so gradients can flow through it."""
    price_changes = paths[:, 1:] - paths[:, :-1]
    hedge_gains = (holdings * price_changes).sum(dim=1)

    previous = torch.cat([torch.zeros_like(holdings[:, :1]), holdings[:, :-1]], dim=1)
    trades = holdings - previous
    trading_costs = cost * (trades.abs() * paths[:, :-1]).sum(dim=1)
    if liquidate_at_expiry:
        trading_costs = trading_costs + cost * holdings[:, -1].abs() * paths[:, -1]

    return premium - payoff + hedge_gains - trading_costs


# ---------------------------------------------------------------------------
# The hedging network
# ---------------------------------------------------------------------------

class HedgeNet(nn.Module):
    """
    Feedforward network: state -> hedge ratio (futures per option).

    State (n_features = 3): log-moneyness ln(F/K), fraction of maturity remaining, previous holding.
    The same weights are used on every rebalancing date; time enters only through the state.
    The output is unconstrained (no squashing into [0, 1]), so nothing call-specific is built in.
    """

    def __init__(self, n_features=3, hidden=64, n_layers=2):
        super().__init__()
        layers = []
        width_in = n_features
        for _ in range(n_layers):
            layers += [nn.Linear(width_in, hidden), nn.ReLU()]
            width_in = hidden
        layers.append(nn.Linear(width_in, 1))
        self.layers = nn.Sequential(*layers)

    def forward(self, state):
        return self.layers(state)


def run_network(net, paths, K, T, payoff, cost=0.0, premium=0.0, liquidate_at_expiry=True):
    """
    Roll the network forward through time along every path at once.

    paths  tensor (n_paths, n_steps + 1)
    Returns (holdings tensor (n_paths, n_steps), P&L tensor (n_paths,)).
    At each date the network sees today's state, including what it currently holds,
    and outputs the new hedge. That output becomes 'previous holding' on the next date.
    """
    n_paths, n_points = paths.shape
    n_steps = n_points - 1
    previous = torch.zeros(n_paths, dtype=paths.dtype)
    holdings = []
    for t in range(n_steps):
        log_moneyness = torch.log(paths[:, t] / K)
        time_left = torch.full_like(previous, (n_steps - t) / n_steps)   # 1 at inception, 1/n_steps on the last date
        state = torch.stack([log_moneyness, time_left, previous], dim=1)
        hedge = net(state).squeeze(-1)
        holdings.append(hedge)
        previous = hedge
    holdings = torch.stack(holdings, dim=1)
    pnl = hedge_pnl_torch(paths, holdings, payoff, cost, premium, liquidate_at_expiry)
    return holdings, pnl


# ---------------------------------------------------------------------------
# Risk measures
# ---------------------------------------------------------------------------

def entropic_risk(pnl, lam):
    """
    Entropic risk measure: (1/lambda) * log E[exp(-lambda * PnL)].
    The certainty-equivalent loss: larger means worse. Computed with log-sum-exp for stability.
    """
    n = pnl.shape[0]
    return (torch.logsumexp(-lam * pnl, dim=0) - math.log(n)) / lam


def cvar(pnl, alpha=0.95):
    """
    Conditional value at risk: the average loss in the worst (1 - alpha) share of outcomes.
    Reported as a positive number (a loss). alpha = 0.95 means the worst 5% of paths.
    """
    losses = -np.asarray(pnl, dtype=float)
    threshold = np.quantile(losses, alpha)
    return float(losses[losses >= threshold].mean())


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def call_payoff_torch(paths, K):
    """Payoff of a call at expiry, per path."""
    return torch.clamp(paths[:, -1] - K, min=0.0)


def train_network(net, train_paths, val_paths, K, T, premium, lam, cost=0.0,
                  epochs=50, batch_size=1024, lr=1e-3, seed=SEED, print_every=5):
    """
    Train the network to minimise the entropic risk of the hedged short-call P&L.

    train_paths, val_paths  arrays (n_paths, n_steps + 1), generated with DIFFERENT seeds
    Each step: run the network on a batch -> P&L -> entropic risk -> gradients -> Adam update.
    After each epoch the network is scored on the validation paths it never trains on.
    The weights from the epoch with the best validation score are restored at the end.
    Returns a list of dicts: epoch, train_loss, val_loss.
    """
    torch.manual_seed(seed)
    train_paths = torch.as_tensor(train_paths, dtype=torch.float32)
    val_paths = torch.as_tensor(val_paths, dtype=torch.float32)
    train_payoff = call_payoff_torch(train_paths, K)
    val_payoff = call_payoff_torch(val_paths, K)

    optimiser = torch.optim.Adam(net.parameters(), lr=lr)
    n_train = train_paths.shape[0]
    history = []
    best_val, best_epoch, best_state = float("inf"), 0, None

    for epoch in range(1, epochs + 1):
        net.train()
        order = torch.randperm(n_train)                  # reshuffle the paths every epoch
        batch_losses = []
        for start in range(0, n_train, batch_size):
            idx = order[start:start + batch_size]
            _, pnl = run_network(net, train_paths[idx], K, T, train_payoff[idx], cost, premium)
            loss = entropic_risk(pnl, lam)
            optimiser.zero_grad()                        # clear last step's gradients
            loss.backward()                              # backpropagation: gradient for every weight
            optimiser.step()                             # Adam nudges every weight
            batch_losses.append(loss.item())

        net.eval()
        with torch.no_grad():                            # scoring only, no learning on validation paths
            _, val_pnl = run_network(net, val_paths, K, T, val_payoff, cost, premium)
            val_loss = entropic_risk(val_pnl, lam).item()
        train_loss = float(np.mean(batch_losses))
        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss})

        if val_loss < best_val:
            best_val, best_epoch, best_state = val_loss, epoch, copy.deepcopy(net.state_dict())
        if epoch == 1 or epoch % print_every == 0 or epoch == epochs:
            print(f"  epoch {epoch:>3} | train loss {train_loss:>8.4f} | validation loss {val_loss:>8.4f}")

    net.load_state_dict(best_state)
    print(f"  best validation loss {best_val:.4f} at epoch {best_epoch}; those weights restored")
    return history


if __name__ == "__main__":
    # Self-check of the training loop: a short run that should cut the risk dramatically.
    F0, K, T, r, sigma = 100.0, 100.0, 30 / 252, 0.0, 0.30
    n_steps, lam = 30, 1.0
    premium = float(black76_price(F0, K, T, r, sigma, "call"))

    train_paths = simulate_gbm_paths(F0, sigma, T, n_steps, n_paths=20_000, seed=SEED)
    val_paths = simulate_gbm_paths(F0, sigma, T, n_steps, n_paths=5_000, seed=SEED + 1)

    # Benchmark on the same validation paths: Black-76 delta, zero cost.
    time_to_expiry = T - (T / n_steps) * np.arange(n_steps)
    val_delta = black76_delta(val_paths[:, :-1], K, time_to_expiry, r, sigma, "call")
    val_payoff = np.maximum(val_paths[:, -1] - K, 0.0)
    pnl_delta = hedge_pnl(val_paths, val_delta, val_payoff, cost=0.0, premium=premium)
    rho_delta = float(entropic_risk(torch.tensor(pnl_delta), lam))
    print(f"Black-76 delta on validation paths: entropic risk {rho_delta:.4f}\n")

    torch.manual_seed(SEED)
    net = HedgeNet()
    print("Training (20,000 paths, batches of 1,024, Adam lr 1e-3, 15 epochs):")
    train_network(net, train_paths, val_paths, K, T, premium, lam, cost=0.0,
                  epochs=15, batch_size=1024, lr=1e-3, print_every=1)

    with torch.no_grad():
        day0_state = torch.tensor([[0.0, 1.0, 0.0]])     # at the money, full maturity, holding nothing
        print(f"\nTrained day-0 hedge {net(day0_state).item():.4f}  vs Black-76 delta {val_delta[0, 0]:.4f}")