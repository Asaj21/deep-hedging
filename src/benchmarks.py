# File: src/benchmarks.py — replace entire file
"""
Benchmark hedging strategies. Each returns an array of holdings (n_paths, n_steps):
the futures position held from step t to step t+1, ready for hedge_pnl().

no_hedge_holdings          the floor: sell the option, do nothing
delta_holdings             Black-76 delta, rebalanced every step
whalley_wilmott_holdings   keep the holding inside delta +/- band_scale * h; when outside, trade to the nearest edge
leland_holdings            Black-76 delta computed at Leland's cost-inflated volatility, rebalanced every step
apo_levy_surfaces          average price options: Levy delta, gamma and in-the-money probability on every date;
                           volatility may be one number (GBM) or one value per path and date (e.g. Heston)
apo_band_holdings          average price options: Levy delta with a Whalley-Wilmott-form band using the APO's gamma
trading_stats              turnover and share of dates with a trade
"""

import numpy as np
from scipy.stats import norm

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

def _apo_levy_any_vol(F, K, sigma, remaining_times, n_total, fixed_sum):
    """
    Levy price, delta and in-the-money probability for an average price call, where F, sigma and fixed_sum
    may all be arrays (one value per path). Same method as pricing.apo_levy, but the double sum
    sum_i sum_j exp(sigma^2 * min(t_i, t_j)) is computed as sum_k (2(n-k)+1) * exp(sigma^2 * t_k) over the
    sorted fixing times: each t_k is the earlier time for exactly 2(n-k)+1 ordered pairs.
    """
    F = np.asarray(F, dtype=float)
    sigma = np.broadcast_to(np.asarray(sigma, dtype=float), F.shape)
    fixed_sum = np.broadcast_to(np.asarray(fixed_sum, dtype=float), F.shape)
    t = np.sort(np.asarray(remaining_times, dtype=float))
    n = len(t)
    if n == 0:
        payoff = np.maximum(fixed_sum / n_total - K, 0.0)
        return payoff, np.zeros_like(F), (fixed_sum / n_total > K).astype(float)
    weights = 2 * (n - np.arange(1, n + 1)) + 1
    s2 = (weights * np.exp(sigma[..., None] ** 2 * t)).sum(axis=-1)
    T_eff = t[-1]
    vol_sqrt_t = np.sqrt(np.log(s2 / n ** 2) / T_eff) * np.sqrt(T_eff)
    m1 = n * F
    K_star = n_total * K - fixed_sum
    certain = K_star <= 0
    K_safe = np.where(certain, 1.0, K_star)
    d1 = (np.log(m1 / K_safe) + 0.5 * vol_sqrt_t ** 2) / vol_sqrt_t
    d2 = d1 - vol_sqrt_t
    price = np.where(certain, (fixed_sum + m1) / n_total - K, (m1 * norm.cdf(d1) - K_safe * norm.cdf(d2)) / n_total)
    delta = np.where(certain, n / n_total, n * norm.cdf(d1) / n_total)
    itm = np.where(certain, 1.0, norm.cdf(d2))
    return price, delta, itm


def apo_levy_surfaces(paths, K, T, sigma, bump=0.005):
    """
    Levy delta, gamma and in-the-money probability for an average price call on every path and date.
    paths: (n_paths, N + 1); fixings on days 1..N; on date t, t fixings have printed (days 1..t).
    sigma: one number (GBM), or an array (n_paths, N) giving the volatility to use on each path and date
           (e.g. the true current volatility under Heston).
    Gamma is numerical: (delta(F up) - delta(F down)) / (2 * bump * F), with the fixed sum held constant.
    Returns three arrays of shape (n_paths, N).
    """
    paths = np.asarray(paths, dtype=float)
    n_paths, n_points = paths.shape
    n_fix = n_points - 1
    dt = T / n_fix
    sigma = np.asarray(sigma, dtype=float)
    fixed = np.concatenate([np.zeros((n_paths, 1)), np.cumsum(paths[:, 1:n_fix], axis=1)], axis=1)
    delta = np.empty((n_paths, n_fix))
    gamma = np.empty((n_paths, n_fix))
    itm = np.empty((n_paths, n_fix))
    for t in range(n_fix):
        remaining = np.arange(1, n_fix - t + 1) * dt
        F = paths[:, t]
        sig_t = sigma if sigma.ndim == 0 else sigma[:, t]
        _, d, p = _apo_levy_any_vol(F, K, sig_t, remaining, n_fix, fixed[:, t])
        _, d_up, _ = _apo_levy_any_vol(F * (1 + bump), K, sig_t, remaining, n_fix, fixed[:, t])
        _, d_dn, _ = _apo_levy_any_vol(F * (1 - bump), K, sig_t, remaining, n_fix, fixed[:, t])
        delta[:, t] = d
        gamma[:, t] = (d_up - d_dn) / (2 * bump * F)
        itm[:, t] = p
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
    # Self-check: (1) new Levy formula = pricing.apo_levy; (2) scalar vol = constant vol grid; (3) Heston preview.
    from src.hedging import hedge_pnl, apo_payoff
    from src.pricing import apo_levy
    from src.results import risk_metrics
    from src.simulate import SEED, simulate_gbm_paths, simulate_heston_paths

    F0, K, sigma, n_fix, lam = 100.0, 100.0, 0.30, 30, 1.0
    T = n_fix / 252

    # (1) Random states: compare with the original pricer
    rng = np.random.default_rng(0)
    worst = 0.0
    for _ in range(200):
        k = int(rng.integers(0, n_fix))
        F = float(rng.uniform(80, 120))
        fixed = float(rng.uniform(80, 120)) * k
        remaining = np.arange(1, n_fix - k + 1) / 252
        p0, d0 = apo_levy(F, K, sigma, remaining, n_fix, fixed_sum=fixed)
        p1, d1, _ = _apo_levy_any_vol(np.array([F]), K, sigma, remaining, n_fix, np.array([fixed]))
        worst = max(worst, abs(float(p0) - float(p1[0])), abs(float(d0) - float(d1[0])))
    print(f"(1) New Levy formula vs pricing.apo_levy, 200 random states, max gap: {worst:.1e}   (should be ~1e-12)")

    # (2) One vol vs a grid filled with the same vol
    paths = simulate_gbm_paths(F0, sigma, T, n_fix, 5_000)
    a = apo_levy_surfaces(paths, K, T, sigma)
    b = apo_levy_surfaces(paths, K, T, np.full((5_000, n_fix), sigma))
    print(f"(2) Scalar vol vs constant vol grid, max gap across delta/gamma/prob: "
          f"{max(np.abs(x - y).max() for x, y in zip(a, b)):.1e}   (should be 0)")

    # (3) Heston preview: what knowing today's vol is worth for an APO (zero cost)
    hp, hv = simulate_heston_paths(F0=F0, v0=0.09, kappa=2.0, theta=0.09, xi=0.5, rho=-0.5, T=T,
                                   n_steps=n_fix, n_paths=20_000, seed=SEED)
    pay = apo_payoff(hp, K)
    prem = float(pay.mean())                                       # rough premium for this preview only
    true_vol = np.sqrt(np.maximum(hv[:, :-1], 0.01 ** 2))
    d_true, _, _ = apo_levy_surfaces(hp, K, T, true_vol)
    d_30, _, _ = apo_levy_surfaces(hp, K, T, 0.30)
    e_true = risk_metrics(hedge_pnl(hp, d_true, pay, cost=0.0, premium=prem), lam)["entropic_risk"]
    e_30 = risk_metrics(hedge_pnl(hp, d_30, pay, cost=0.0, premium=prem), lam)["entropic_risk"]
    print(f"(3) Heston rho -0.5, zero cost, 20,000 paths: Levy at true vol {e_true:.4f} | Levy at constant 30% {e_30:.4f} "
          f"| improvement {100 * (1 - e_true / e_30):.0f}%   (vanilla in Phase 3: 28%)")