# File: src/hedging.py — replace entire file
"""
Hedging P&L accounting, the hedging network, risk measures and the training loop.

hedge_pnl()           NumPy P&L for any array of holdings (used by benchmarks; tested in Phase 0)
hedge_pnl_torch()     identical accounting in PyTorch, so autodiff can trace through it
HedgeNet              the neural network: state -> raw output, same weights every day
policy_hedge()        turns the raw output into a hedge: "level" or "trade" (hedge = previous + output)
run_network()         rolls the policy through time along each path, returns holdings and P&L.
                      Optional extra_features (variance under Heston, averaging state for APOs) join the state.
apo_payoff()          payoff of an average price call: max(mean of fixings on days 1..N - K, 0)
apo_state_features()  the three APO state inputs on every rebalancing date
entropic_risk()       training loss: (1/lambda) * log E[exp(-lambda * PnL)]
cvar()                reporting metric: average loss in the worst (1 - alpha) of outcomes
train_network()       the training loop: Adam on the entropic risk, best-validation weights kept.
                      Optional per-path payoffs (e.g. APO); default is the vanilla call on the final price.
"""

import copy
import math

import numpy as np
import torch
import torch.nn as nn

from src.pricing import black76_price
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
# The hedging network and how its output becomes a hedge
# ---------------------------------------------------------------------------

class HedgeNet(nn.Module):
    """
    Feedforward network: state -> one raw number.

    Base state (3 features): log-moneyness ln(F/K), fraction of maturity remaining, previous holding.
    Extra features are appended, so n_features = 3 + extras
    (Heston: + variance/theta; average price options: + running average/K, fraction elapsed, locked exposure).
    The same weights are used on every rebalancing date; time enters only through the state.
    The output is unconstrained (no squashing), so nothing contract-specific is built in.
    What the raw number MEANS is decided by policy_hedge(): a hedge level, or a trade.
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


def policy_hedge(net, state, previous, output_mode="level"):
    """
    Turn the network's raw output into the new hedge.
    "level": the output IS the new hedge (Phase 1 default).
    "trade": the output is the TRADE, so new hedge = previous holding + output.
             Not trading then simply means outputting zero.
    """
    raw = net(state).squeeze(-1)
    if output_mode == "level":
        return raw
    if output_mode == "trade":
        return previous + raw
    raise ValueError(f"output_mode must be 'level' or 'trade', got {output_mode!r}")


def run_network(net, paths, K, T, payoff, cost=0.0, premium=0.0, liquidate_at_expiry=True,
                output_mode="level", extra_features=None):
    """
    Roll the policy forward through time along every path at once.

    paths           tensor (n_paths, n_steps + 1)
    payoff          tensor (n_paths,): what the short option pays at expiry
    extra_features  optional tensor (n_paths, n_steps, n_extra): extra state on each rebalancing date.
                    None = the original 3-feature state.
    Returns (holdings tensor (n_paths, n_steps), P&L tensor (n_paths,)).
    At each date the network sees today's state, including what it currently holds,
    and the policy sets the new hedge. That hedge becomes 'previous holding' on the next date.
    """
    n_paths, n_points = paths.shape
    n_steps = n_points - 1
    previous = torch.zeros(n_paths, dtype=paths.dtype)
    holdings = []
    for t in range(n_steps):
        log_moneyness = torch.log(paths[:, t] / K)
        time_left = torch.full_like(previous, (n_steps - t) / n_steps)   # 1 at inception, 1/n_steps on the last date
        state = torch.stack([log_moneyness, time_left, previous], dim=1)
        if extra_features is not None:
            state = torch.cat([state, extra_features[:, t, :]], dim=1)
        hedge = policy_hedge(net, state, previous, output_mode)
        holdings.append(hedge)
        previous = hedge
    holdings = torch.stack(holdings, dim=1)
    pnl = hedge_pnl_torch(paths, holdings, payoff, cost, premium, liquidate_at_expiry)
    return holdings, pnl


# ---------------------------------------------------------------------------
# Average price options (Phase 4)
# ---------------------------------------------------------------------------

def apo_payoff(paths, K):
    """Average price call: max(mean of the fixings on days 1..N - K, 0). paths: array (n_paths, N + 1)."""
    paths = np.asarray(paths, dtype=float)
    return np.maximum(paths[:, 1:].mean(axis=1) - K, 0.0)


def apo_state_features(paths, K):
    """
    The three APO state inputs on every rebalancing date t = 0 .. N-1, shape (n_paths, N, 3).
    On date t exactly t fixings have printed (days 1..t); the hedge set on date t is held into fixing t+1.
      [0] running average of fixings so far / K   (1.0 before the first fixing: neutral, as pre-registered)
      [1] fraction of fixings elapsed, t / N
      [2] locked exposure = sum of fixings so far / (N * K)
    """
    paths = np.asarray(paths, dtype=float)
    n_paths, n_points = paths.shape
    n_fix = n_points - 1
    fixed_sum = np.concatenate([np.zeros((n_paths, 1)), np.cumsum(paths[:, 1:n_fix], axis=1)], axis=1)
    t = np.arange(n_fix)
    running_avg = np.where(t > 0, fixed_sum / np.maximum(t, 1), K) / K
    frac_elapsed = np.broadcast_to(t / n_fix, (n_paths, n_fix))
    locked = fixed_sum / (n_fix * K)
    return np.stack([running_avg, frac_elapsed, locked], axis=2)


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
    """Payoff of a vanilla call at expiry, per path."""
    return torch.clamp(paths[:, -1] - K, min=0.0)


def train_network(net, train_paths, val_paths, K, T, premium, lam, cost=0.0,
                  epochs=50, batch_size=1024, lr=1e-3, seed=SEED, print_every=5, output_mode="level",
                  train_extra=None, val_extra=None, train_payoff=None, val_payoff=None):
    """
    Train the network to minimise the entropic risk of the hedged short-option P&L.

    train_paths, val_paths      arrays (n_paths, n_steps + 1), generated with DIFFERENT seeds
    train_extra, val_extra      optional arrays (n_paths, n_steps, n_extra) of extra state features
    train_payoff, val_payoff    optional arrays (n_paths,) of payoffs (e.g. average price options);
                                default: vanilla call on the final price
    Each step: run the policy on a batch -> P&L -> entropic risk -> gradients -> Adam update.
    After each epoch the network is scored on the validation paths it never trains on.
    The weights from the epoch with the best validation score are restored at the end.
    Returns a list of dicts: epoch, train_loss, val_loss.
    """
    torch.manual_seed(seed)
    train_paths = torch.as_tensor(train_paths, dtype=torch.float32)
    val_paths = torch.as_tensor(val_paths, dtype=torch.float32)
    train_extra = None if train_extra is None else torch.as_tensor(train_extra, dtype=torch.float32)
    val_extra = None if val_extra is None else torch.as_tensor(val_extra, dtype=torch.float32)
    train_payoff = (call_payoff_torch(train_paths, K) if train_payoff is None
                    else torch.as_tensor(train_payoff, dtype=torch.float32))
    val_payoff = (call_payoff_torch(val_paths, K) if val_payoff is None
                  else torch.as_tensor(val_payoff, dtype=torch.float32))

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
            batch_extra = None if train_extra is None else train_extra[idx]
            _, pnl = run_network(net, train_paths[idx], K, T, train_payoff[idx], cost, premium,
                                 output_mode=output_mode, extra_features=batch_extra)
            loss = entropic_risk(pnl, lam)
            optimiser.zero_grad()                        # clear last step's gradients
            loss.backward()                              # backpropagation: gradient for every weight
            optimiser.step()                             # Adam nudges every weight
            batch_losses.append(loss.item())

        net.eval()
        with torch.no_grad():                            # scoring only, no learning on validation paths
            _, val_pnl = run_network(net, val_paths, K, T, val_payoff, cost, premium,
                                     output_mode=output_mode, extra_features=val_extra)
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
    # Self-check: (1) old behaviour unchanged; (2) APO features correct; (3) APO training works.
    import json
    from pathlib import Path

    from src.pricing import apo_levy

    project_root = Path(__file__).resolve().parent.parent
    out_dir2 = project_root / "outputs" / "phase2"
    with open(out_dir2 / "config.json") as f:
        c2 = json.load(f)

    # (1) Backward compatibility: re-score the Phase 2 trade-mode 10bp network on the Phase 2 validation paths
    premium2 = float(black76_price(c2["F0"], c2["K"], c2["T"], c2["r"], c2["sigma"], "call"))
    val_paths2 = simulate_gbm_paths(c2["F0"], c2["sigma"], c2["T"], c2["n_steps"], c2["n_val"], seed=c2["seed_val"])
    net10 = HedgeNet(n_features=3, hidden=c2["hidden"], n_layers=c2["n_layers"])
    net10.load_state_dict(torch.load(out_dir2 / "hedge_net_trade_10bp.pt"))
    net10.eval()
    val_t = torch.tensor(val_paths2, dtype=torch.float32)
    with torch.no_grad():
        _, pnl = run_network(net10, val_t, c2["K"], c2["T"], call_payoff_torch(val_t, c2["K"]),
                             cost=0.001, premium=premium2, output_mode="trade")
    print(f"(1) Phase 2 trade-mode 10bp network, validation entropic risk: {entropic_risk(pnl, c2['lam']).item():.4f}"
          f"   (recorded in Phase 2: 0.4916)")

    # (2) APO features along one path
    F0, K, sigma, n_fix = 100.0, 100.0, 0.30, 30
    T = n_fix / 252
    demo = simulate_gbm_paths(F0, sigma, T, n_fix, 1, seed=SEED)
    feats = apo_state_features(demo, K)
    print("\n(2) APO state on one path: [running average/K, fraction elapsed, locked exposure]")
    for t in (0, 1, 15, 29):
        print(f"    date {t:>2} ({t} fixings printed): {np.round(feats[0, t], 4)}   "
              f"check: mean of fixings so far = {demo[0, 1:t + 1].mean() if t > 0 else float('nan'):.3f}")

    # (3) Short APO training run (a check, not a result)
    premium_apo = float(apo_levy(F0, K, sigma, np.arange(1, n_fix + 1) / 252, n_fix)[0])
    tr = simulate_gbm_paths(F0, sigma, T, n_fix, 20_000, seed=SEED)
    va = simulate_gbm_paths(F0, sigma, T, n_fix, 5_000, seed=SEED + 1)
    print(f"\n(3) APO call, 10bp, premium {premium_apo:.4f}, 6-input network, 20,000 paths, 10 epochs:")
    torch.manual_seed(SEED)
    net_apo = HedgeNet(n_features=6)
    train_network(net_apo, tr, va, K, T, premium_apo, 1.0, cost=0.001, epochs=10, batch_size=1024, lr=1e-3,
                  print_every=2, output_mode="trade",
                  train_extra=apo_state_features(tr, K), val_extra=apo_state_features(va, K),
                  train_payoff=apo_payoff(tr, K), val_payoff=apo_payoff(va, K))