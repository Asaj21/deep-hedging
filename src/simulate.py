# File: src/simulate.py — replace entire file
"""
Path simulation for futures prices.

simulate_gbm_paths()      geometric Brownian motion, simulated exactly in log space (Phases 0-2)
mc_price_european()       Monte Carlo price of a European option under GBM, with standard error
simulate_heston_paths()   Heston stochastic volatility: futures price AND variance paths (Phase 3)
mc_price_heston()         Monte Carlo price of a European option under Heston, with standard error
implied_vol_black76()     the Black-76 volatility that reproduces a given option price
"""

import numpy as np
from scipy.optimize import brentq

from src.pricing import black76_price

SEED = 42  # default seed; every experiment records the seed it used


def simulate_gbm_paths(F0, sigma, T, n_steps, n_paths, seed=SEED, mu=0.0):
    """
    Simulate futures price paths under GBM.

    Returns an array of shape (n_paths, n_steps + 1).
    Column 0 is today's price F0; column n_steps is the price at expiry.
    mu is the drift. It is 0 under the pricing measure; it stays 0 in our
    hedging experiments unless we deliberately switch it on.
    """
    rng = np.random.default_rng(seed)
    dt = T / n_steps
    Z = rng.standard_normal((n_paths, n_steps))
    log_increments = (mu - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * Z
    log_paths = np.concatenate(
        [np.zeros((n_paths, 1)), np.cumsum(log_increments, axis=1)], axis=1
    )
    return F0 * np.exp(log_paths)


def mc_price_european(F0, K, T, r, sigma, option_type="call", n_paths=200_000, seed=SEED):
    """
    Monte Carlo price of a European option on a future under GBM.

    Returns (price, standard_error).
    Only the terminal price matters for a European payoff, so we simulate it in one step.
    """
    if option_type not in ("call", "put"):
        raise ValueError(f"option_type must be 'call' or 'put', got {option_type!r}")
    rng = np.random.default_rng(seed)
    Z = rng.standard_normal(n_paths)
    F_T = F0 * np.exp(-0.5 * sigma**2 * T + sigma * np.sqrt(T) * Z)
    if option_type == "call":
        payoff = np.maximum(F_T - K, 0.0)
    else:
        payoff = np.maximum(K - F_T, 0.0)
    discounted = np.exp(-r * T) * payoff
    price = discounted.mean()
    standard_error = discounted.std(ddof=1) / np.sqrt(n_paths)
    return float(price), float(standard_error)


def simulate_heston_paths(F0, v0, kappa, theta, xi, rho, T, n_steps, n_paths,
                          seed=SEED, substeps=8, mu=0.0):
    """
    Simulate futures prices under Heston stochastic volatility.

        dF/F = mu dt + sqrt(v) dW1
        dv   = kappa (theta - v) dt + xi sqrt(v) dW2,     corr(dW1, dW2) = rho

    v0     starting variance (0.09 = 30% vol)
    kappa  speed at which variance is pulled back towards theta
    theta  long-run variance
    xi     volatility of variance ("vol of vol")
    rho    correlation between price shocks and variance shocks

    Simulated with `substeps` small steps per rebalancing date (for accuracy), but recorded only
    on the n_steps + 1 rebalancing dates. Price: log-Euler step, an exact martingale given the
    variance at the start of each step. Variance: Euler step with full truncation (max(v, 0)
    wherever v is used), the standard fix for the rare step that would go negative.

    Returns (paths, variances), each of shape (n_paths, n_steps + 1).
    """
    rng = np.random.default_rng(seed)
    dt = T / (n_steps * substeps)
    log_f = np.zeros(n_paths)
    v = np.full(n_paths, float(v0))
    paths = np.empty((n_paths, n_steps + 1))
    variances = np.empty((n_paths, n_steps + 1))
    paths[:, 0] = F0
    variances[:, 0] = v0
    orth = np.sqrt(1.0 - rho**2)
    for day in range(n_steps):
        for _ in range(substeps):
            z1 = rng.standard_normal(n_paths)
            z2 = rho * z1 + orth * rng.standard_normal(n_paths)       # correlated with the price shock
            v_pos = np.maximum(v, 0.0)
            log_f += (mu - 0.5 * v_pos) * dt + np.sqrt(v_pos * dt) * z1
            v = v + kappa * (theta - v_pos) * dt + xi * np.sqrt(v_pos * dt) * z2
        paths[:, day + 1] = F0 * np.exp(log_f)
        variances[:, day + 1] = np.maximum(v, 0.0)
    return paths, variances


def mc_price_heston(F0, K, T, r, v0, kappa, theta, xi, rho, option_type="call",
                    n_paths=200_000, seed=SEED, n_steps=30, substeps=8):
    """Monte Carlo price of a European option on a future under Heston. Returns (price, standard_error)."""
    if option_type not in ("call", "put"):
        raise ValueError(f"option_type must be 'call' or 'put', got {option_type!r}")
    paths, _ = simulate_heston_paths(F0, v0, kappa, theta, xi, rho, T, n_steps, n_paths,
                                     seed=seed, substeps=substeps)
    F_T = paths[:, -1]
    payoff = np.maximum(F_T - K, 0.0) if option_type == "call" else np.maximum(K - F_T, 0.0)
    discounted = np.exp(-r * T) * payoff
    return float(discounted.mean()), float(discounted.std(ddof=1) / np.sqrt(n_paths))


def implied_vol_black76(price, F, K, T, r, option_type="call"):
    """The Black-76 volatility that reproduces `price` (solved numerically)."""
    return float(brentq(lambda s: float(black76_price(F, K, T, r, s, option_type)) - price, 1e-4, 5.0))


if __name__ == "__main__":
    # Self-check of the Heston simulator: martingale, variance level, truncation, and the smile.
    F0, T, n_steps = 100.0, 30 / 252, 30
    v0, kappa, theta, xi = 0.09, 2.0, 0.09, 0.5
    n_paths = 100_000
    print(f"Heston: v0 = theta = {theta} (30% vol), kappa = {kappa}, xi = {xi}; "
          f"Feller 2*kappa*theta = {2 * kappa * theta:.2f} vs xi^2 = {xi ** 2:.2f}")

    for rho in (-0.5, 0.3):
        paths, variances = simulate_heston_paths(F0, v0, kappa, theta, xi, rho, T, n_steps, n_paths)
        F_T, v_T = paths[:, -1], variances[:, -1]
        expected_v_T = theta + (v0 - theta) * np.exp(-kappa * T)
        print(f"\nrho = {rho:+.1f}")
        print(f"  average terminal F = {F_T.mean():.3f} +/- {F_T.std(ddof=1) / np.sqrt(n_paths):.3f}   (martingale: 100)")
        print(f"  average terminal variance = {v_T.mean():.4f} +/- {v_T.std(ddof=1) / np.sqrt(n_paths):.4f}   "
              f"(theory {expected_v_T:.4f})")
        print(f"  terminal vol range (5th-95th pct): {np.sqrt(np.quantile(v_T, 0.05)):.1%} to {np.sqrt(np.quantile(v_T, 0.95)):.1%}")
        print(f"  share of recorded variances floored at zero: {(variances[:, 1:] == 0).mean():.4%}")

        print("  implied vol smile (Black-76 vol that reproduces the Heston call price):")
        for K in (90.0, 95.0, 100.0, 105.0, 110.0):
            price = float(np.maximum(F_T - K, 0.0).mean())
            print(f"    K = {K:>5.0f}: price {price:6.3f}  implied vol {implied_vol_black76(price, F0, K, T, 0.0):.2%}")