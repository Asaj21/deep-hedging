# File: src/benchmarks.py — replace entire file
"""
Benchmark hedging strategies. Each returns an array of holdings (n_paths, n_steps):
the futures position held from step t to step t+1, ready for hedge_pnl().

no_hedge_holdings          the floor: sell the option, do nothing
delta_holdings             Black-76 delta, rebalanced every step
whalley_wilmott_holdings   keep the holding inside delta +/- band_scale * h; when outside, trade to the nearest edge
leland_holdings            Black-76 delta computed at Leland's cost-inflated volatility, rebalanced every step
trading_stats              turnover and share of dates with a trade
"""

import numpy as np

from src.pricing import black76_delta, black76_gamma


def _time_to_expiry(T, n_steps):
    """Time to expiry at each rebalancing date t = 0 .. n_steps-1 (never zero)."""
    return T - (T / n_steps) * np.arange(n_steps)


def no_hedge_holdings(paths):
    """The floor: hold nothing."""
    return np.zeros((paths.shape[0], paths.shape[1] - 1))


def delta_holdings(paths, K, T, sigma, r=0.0, option_type="call"):
    """Black-76 delta at every date on every path."""
    n_steps = paths.shape[1] - 1
    return black76_delta(paths[:, :-1], K, _time_to_expiry(T, n_steps), r, sigma, option_type)


def whalley_wilmott_band(paths, K, T, sigma, cost, lam, r=0.0):
    """
    Half-width of the Whalley-Wilmott (1997) no-trade band at every date:
        h = (3/2 * exp(-r tau) * c * F * gamma^2 / lambda)^(1/3)
    c is the proportional (one-way) cost, lambda the exponential-utility risk aversion
    (the same lambda as the network's entropic loss). Derived assuming continuous monitoring.
    """
    n_steps = paths.shape[1] - 1
    tau = _time_to_expiry(T, n_steps)
    F = paths[:, :-1]
    gamma = black76_gamma(F, K, tau, r, sigma)
    return (1.5 * np.exp(-r * tau) * cost * F * gamma ** 2 / lam) ** (1.0 / 3.0)


def whalley_wilmott_holdings(paths, K, T, sigma, cost, lam, r=0.0, option_type="call", band_scale=1.0):
    """
    Whalley-Wilmott hedge: start at delta on day 0, then each date keep the previous holding
    if it lies within [delta - s*h, delta + s*h]; otherwise trade to the NEAREST edge of the band.
    band_scale s = 1 is the textbook band; s < 1 narrows it; s = 0 reproduces daily delta exactly.
    The holding is path-dependent (hysteresis): it depends on where you came from, not only where F is.
    """
    target = delta_holdings(paths, K, T, sigma, r, option_type)
    half_width = band_scale * whalley_wilmott_band(paths, K, T, sigma, cost, lam, r)
    lower, upper = target - half_width, target + half_width

    holdings = np.empty_like(target)
    holdings[:, 0] = target[:, 0]                 # day 0: open the hedge at delta
    for t in range(1, target.shape[1]):
        holdings[:, t] = np.clip(holdings[:, t - 1], lower[:, t], upper[:, t])
    return holdings


def leland_volatility(sigma, cost, dt):
    """
    Leland (1985) adjusted volatility for a SHORT option position:
        sigma_L^2 = sigma^2 * (1 + sqrt(2/pi) * k / (sigma * sqrt(dt)))
    k is the ROUND-TRIP proportional cost; our cost is charged each way, so k = 2 * cost.
    """
    k = 2.0 * cost
    return sigma * np.sqrt(1.0 + np.sqrt(2.0 / np.pi) * k / (sigma * np.sqrt(dt)))


def leland_holdings(paths, K, T, sigma, cost, r=0.0, option_type="call"):
    """Black-76 delta computed at Leland's inflated volatility, rebalanced every date."""
    n_steps = paths.shape[1] - 1
    sigma_leland = leland_volatility(sigma, cost, T / n_steps)
    return delta_holdings(paths, K, T, sigma_leland, r, option_type)


def trading_stats(holdings, tol=1e-9):
    """
    Average turnover per option (sum of |trades|, including the day-0 opening trade and the
    expiry unwind) and the share of rebalancing dates on which any trade happens.
    """
    holdings = np.asarray(holdings, dtype=float)
    previous = np.concatenate([np.zeros((holdings.shape[0], 1)), holdings[:, :-1]], axis=1)
    trades = holdings - previous
    turnover = np.abs(trades).sum(axis=1) + np.abs(holdings[:, -1])          # + unwind at expiry
    share_trading = (np.abs(trades[:, 1:]) > tol).mean()                     # dates after day 0
    return float(turnover.mean()), float(share_trading)


if __name__ == "__main__":
    # Self-check: all four benchmarks on the same 20,000 paths at 10bp, lambda = 1,
    # then a first look at how the Whalley-Wilmott band width affects risk under DAILY rebalancing.
    from src.hedging import hedge_pnl
    from src.pricing import black76_price
    from src.results import risk_metrics
    from src.simulate import simulate_gbm_paths

    F0, K, T, r, sigma = 100.0, 100.0, 30 / 252, 0.0, 0.30
    n_steps, cost, lam = 30, 0.001, 1.0
    premium = float(black76_price(F0, K, T, r, sigma, "call"))
    paths = simulate_gbm_paths(F0, sigma, T, n_steps, 20_000)
    payoff = np.maximum(paths[:, -1] - K, 0.0)

    def report(name, holdings):
        pnl = hedge_pnl(paths, holdings, payoff, cost=cost, premium=premium)
        m = risk_metrics(pnl, lam)
        turnover, share = trading_stats(holdings)
        print(f"{name:<22} {m['mean_pnl']:>8.4f} {m['std_pnl']:>8.4f} {m['entropic_risk']:>9.4f} "
              f"{m['cvar95']:>8.4f} {m['cvar99']:>8.4f} {turnover:>9.3f} {100 * share:>13.1f}%")

    header = f"{'strategy':<22} {'mean':>8} {'std':>8} {'entropic':>9} {'CVaR95':>8} {'CVaR99':>8} {'turnover':>9} {'% days traded':>14}"
    print(f"Leland volatility at {cost * 1e4:.0f}bp, daily: {leland_volatility(sigma, cost, T / n_steps):.4f} (vs {sigma})\n")
    print(header)
    report("no hedge", no_hedge_holdings(paths))
    report("Black-76 delta", delta_holdings(paths, K, T, sigma))
    report("Whalley-Wilmott", whalley_wilmott_holdings(paths, K, T, sigma, cost, lam))
    report("Leland", leland_holdings(paths, K, T, sigma, cost))

    # Sanity check: a band of zero width must reproduce daily delta exactly
    gap = np.abs(whalley_wilmott_holdings(paths, K, T, sigma, cost, lam, band_scale=0.0)
                 - delta_holdings(paths, K, T, sigma)).max()
    print(f"\nWW at band_scale 0 vs daily delta, max holding gap: {gap:.1e}   (should be 0)")

    print(f"\nWhalley-Wilmott band-scale sweep at {cost * 1e4:.0f}bp (1.0 = textbook band)")
    print(header)
    for scale in (0.0, 0.25, 0.5, 0.75, 1.0, 1.5):
        report(f"WW scale {scale:.2f}", whalley_wilmott_holdings(paths, K, T, sigma, cost, lam, band_scale=scale))