# File: src/benchmarks.py — replace entire file
"""
Benchmark hedging strategies. Each returns an array of holdings (n_paths, n_steps):
the futures position held from step t to step t+1, ready for hedge_pnl().

no_hedge_holdings          the floor: sell the option, do nothing
delta_holdings             Black-76 delta, rebalanced every step
whalley_wilmott_holdings   keep the holding inside delta +/- band_scale * h; when outside, trade to the nearest edge
leland_holdings            Black-76 delta computed at Leland's cost-inflated volatility, rebalanced every step
apo_levy_surfaces          average price options: Levy delta, gamma and in-the-money probability on every date
apo_band_holdings          average price options: Levy delta with a Whalley-Wilmott-form band using the APO's gamma
trading_stats              turnover and share of dates with a trade
"""

import numpy as np

from src.pricing import black76_delta, black76_gamma, apo_levy, apo_itm_probability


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


def _band_hedge(target, half_width):
    """Start at the target on day 0; then keep the previous holding inside target +/- half_width,
    otherwise trade to the NEAREST edge. Path-dependent (hysteresis)."""
    lower, upper = target - half_width, target + half_width
    holdings = np.empty_like(target)
    holdings[:, 0] = target[:, 0]
    for t in range(1, target.shape[1]):
        holdings[:, t] = np.clip(holdings[:, t - 1], lower[:, t], upper[:, t])
    return holdings


def whalley_wilmott_holdings(paths, K, T, sigma, cost, lam, r=0.0, option_type="call", band_scale=1.0):
    """
    Whalley-Wilmott hedge: start at delta on day 0, then each date keep the previous holding
    if it lies within [delta - s*h, delta + s*h]; otherwise trade to the NEAREST edge of the band.
    band_scale s = 1 is the textbook band; s < 1 narrows it; s = 0 reproduces daily delta exactly.
    """
    target = delta_holdings(paths, K, T, sigma, r, option_type)
    half_width = band_scale * whalley_wilmott_band(paths, K, T, sigma, cost, lam, r)
    return _band_hedge(target, half_width)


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


# ---------------------------------------------------------------------------
# Average price options (Phase 4)
# ---------------------------------------------------------------------------

def apo_levy_surfaces(paths, K, T, sigma, bump=0.005):
    """
    Levy delta, gamma and in-the-money probability for an average price call on every path and date.
    paths: (n_paths, N + 1); fixings on days 1..N; on date t, t fixings have printed (days 1..t).
    Gamma is numerical: (delta(F up) - delta(F down)) / (2 * bump * F), with the fixed sum held constant.
    Returns three arrays of shape (n_paths, N).
    """
    paths = np.asarray(paths, dtype=float)
    n_paths, n_points = paths.shape
    n_fix = n_points - 1
    dt = T / n_fix
    fixed = np.concatenate([np.zeros((n_paths, 1)), np.cumsum(paths[:, 1:n_fix], axis=1)], axis=1)
    delta = np.empty((n_paths, n_fix))
    gamma = np.empty((n_paths, n_fix))
    itm = np.empty((n_paths, n_fix))
    for t in range(n_fix):
        remaining = np.arange(1, n_fix - t + 1) * dt
        F = paths[:, t]
        _, d = apo_levy(F, K, sigma, remaining, n_fix, fixed_sum=fixed[:, t])
        _, d_up = apo_levy(F * (1 + bump), K, sigma, remaining, n_fix, fixed_sum=fixed[:, t])
        _, d_dn = apo_levy(F * (1 - bump), K, sigma, remaining, n_fix, fixed_sum=fixed[:, t])
        delta[:, t] = d
        gamma[:, t] = (d_up - d_dn) / (2 * bump * F)
        itm[:, t] = apo_itm_probability(F, K, sigma, remaining, n_fix, fixed_sum=fixed[:, t])
    return delta, gamma, itm


def apo_band_holdings(paths, delta, gamma, cost, lam, band_scale):
    """
    Levy delta with a Whalley-Wilmott-form no-trade band using the APO's own gamma:
        half-width = band_scale * (1.5 * c * F * gamma^2 / lambda)^(1/3)
    band_scale 0 reproduces daily Levy delta. When the payoff is certain, gamma = 0 and the band vanishes.
    """
    F = np.asarray(paths, dtype=float)[:, :-1]
    half_width = band_scale * (1.5 * cost * F * np.maximum(gamma, 0.0) ** 2 / lam) ** (1.0 / 3.0)
    return _band_hedge(delta, half_width)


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
    # Self-check of the APO benchmarks on 20,000 GBM paths.
    from src.hedging import hedge_pnl, apo_payoff
    from src.results import risk_metrics
    from src.simulate import simulate_gbm_paths

    F0, K, sigma, n_fix, lam = 100.0, 100.0, 0.30, 30, 1.0
    T = n_fix / 252
    premium = float(apo_levy(F0, K, sigma, np.arange(1, n_fix + 1) / 252, n_fix)[0])
    paths = simulate_gbm_paths(F0, sigma, T, n_fix, 20_000)
    payoff = apo_payoff(paths, K)
    delta, gamma, itm = apo_levy_surfaces(paths, K, T, sigma)

    m0 = risk_metrics(hedge_pnl(paths, delta, payoff, cost=0.0, premium=premium), lam)
    print(f"1) Levy-delta hedge of a short APO call, zero cost: mean {m0['mean_pnl']:.4f} | std {m0['std_pnl']:.4f} | "
          f"entropic {m0['entropic_risk']:.4f} | CVaR95 {m0['cvar95']:.4f}")
    print(f"   (vanilla call, Phase 0: std 0.647, entropic ~0.24)")

    gap = np.abs(apo_band_holdings(paths, delta, gamma, 0.001, lam, 0.0) - delta).max()
    print(f"\n2) Band scale 0 vs daily Levy delta, max holding gap: {gap:.1e}   (should be 0)")

    print("\n3) Band-scale sweep at 10bp")
    print(f"   {'scale':>6} {'mean':>8} {'std':>8} {'entropic':>9} {'turnover':>9} {'% days traded':>14}")
    for scale in (0.0, 0.25, 0.5, 0.75, 1.0, 1.5):
        h = apo_band_holdings(paths, delta, gamma, 0.001, lam, scale)
        m = risk_metrics(hedge_pnl(paths, h, payoff, cost=0.001, premium=premium), lam)
        turnover, share = trading_stats(h)
        print(f"   {scale:>6.2f} {m['mean_pnl']:>8.4f} {m['std_pnl']:>8.4f} {m['entropic_risk']:>9.4f} "
              f"{turnover:>9.3f} {100 * share:>13.1f}%")

    print("\n4) Gate criterion 2 previewed on Levy delta itself (deep ITM: prob > 0.97; deep OTM: prob < 0.03)")
    print(f"   {'date':>4} {'(30-t)/30':>10} {'ITM mean':>9} {'n ITM':>7} {'OTM mean':>9} {'n OTM':>7}")
    for t in (1, 5, 10, 15, 20, 25, 29):
        deep_in, deep_out = itm[:, t] > 0.97, itm[:, t] < 0.03
        print(f"   {t:>4} {(n_fix - t) / n_fix:>10.4f} "
              f"{delta[deep_in, t].mean() if deep_in.any() else float('nan'):>9.4f} {deep_in.sum():>7} "
              f"{delta[deep_out, t].mean() if deep_out.any() else float('nan'):>9.4f} {deep_out.sum():>7}")