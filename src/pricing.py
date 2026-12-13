# File: src/pricing.py — replace entire file
"""
Option pricing for European options on futures.

Black-76 (Phases 0-2): price, delta, gamma, vega, theta. All accept numbers or NumPy arrays.
Heston (Phase 3): semi-closed-form price via the characteristic function.
Average price options (Phase 4): Turnbull-Wakeman / Levy moment-matching price and delta.

Inputs:
    F      futures price
    K      strike
    T      time to expiry in years (must be > 0)
    r      continuously compounded risk-free rate
    sigma  annualised volatility (0.30 = 30%)
    option_type  "call" or "put"
"""

import numpy as np
from scipy.integrate import quad
from scipy.stats import norm


def _check_option_type(option_type):
    if option_type not in ("call", "put"):
        raise ValueError(f"option_type must be 'call' or 'put', got {option_type!r}")


def _d1_d2(F, K, T, sigma):
    """The two standardised distances used in every Black-76 formula."""
    F = np.asarray(F, dtype=float)
    K = np.asarray(K, dtype=float)
    T = np.asarray(T, dtype=float)
    sigma = np.asarray(sigma, dtype=float)
    if np.any(T <= 0):
        raise ValueError("T must be strictly positive; at expiry use the payoff instead.")
    if np.any(sigma <= 0):
        raise ValueError("sigma must be strictly positive.")
    vol_sqrt_t = sigma * np.sqrt(T)
    d1 = (np.log(F / K) + 0.5 * sigma**2 * T) / vol_sqrt_t
    d2 = d1 - vol_sqrt_t
    return d1, d2


def black76_price(F, K, T, r, sigma, option_type="call"):
    """Black-76 premium."""
    _check_option_type(option_type)
    d1, d2 = _d1_d2(F, K, T, sigma)
    df = np.exp(-np.asarray(r, dtype=float) * np.asarray(T, dtype=float))
    if option_type == "call":
        return df * (F * norm.cdf(d1) - K * norm.cdf(d2))
    return df * (K * norm.cdf(-d2) - F * norm.cdf(-d1))


def black76_delta(F, K, T, r, sigma, option_type="call"):
    """dV/dF: number of futures per option. This is the hedge ratio."""
    _check_option_type(option_type)
    d1, _ = _d1_d2(F, K, T, sigma)
    df = np.exp(-np.asarray(r, dtype=float) * np.asarray(T, dtype=float))
    if option_type == "call":
        return df * norm.cdf(d1)
    return -df * norm.cdf(-d1)


def black76_gamma(F, K, T, r, sigma):
    """d2V/dF2: how fast delta changes as F moves. Same for calls and puts."""
    d1, _ = _d1_d2(F, K, T, sigma)
    df = np.exp(-np.asarray(r, dtype=float) * np.asarray(T, dtype=float))
    return df * norm.pdf(d1) / (np.asarray(F, dtype=float) * sigma * np.sqrt(T))


def black76_vega(F, K, T, r, sigma):
    """dV/dsigma per 1 vol point (i.e. per 0.01 of sigma). Same for calls and puts."""
    d1, _ = _d1_d2(F, K, T, sigma)
    df = np.exp(-np.asarray(r, dtype=float) * np.asarray(T, dtype=float))
    return df * np.asarray(F, dtype=float) * norm.pdf(d1) * np.sqrt(T) / 100.0


def black76_theta(F, K, T, r, sigma, option_type="call", days_per_year=252):
    """Change in option value per day of time passing (usually negative for a long option)."""
    _check_option_type(option_type)
    d1, _ = _d1_d2(F, K, T, sigma)
    df = np.exp(-np.asarray(r, dtype=float) * np.asarray(T, dtype=float))
    price = black76_price(F, K, T, r, sigma, option_type)
    decay = -df * np.asarray(F, dtype=float) * norm.pdf(d1) * sigma / (2.0 * np.sqrt(T))
    theta_per_year = decay + r * price
    return theta_per_year / days_per_year


# ---------------------------------------------------------------------------
# Heston (Phase 3)
# ---------------------------------------------------------------------------

def heston_char_func(u, T, v0, kappa, theta, xi, rho):
    """
    Characteristic function of ln(F_T / F_0) under Heston with a driftless futures price:
        E[exp(i u ln(F_T / F_0))]
    Written in the "little Heston trap" form (Albrecher et al. 2007), which avoids the
    complex-logarithm branch jumps of the original 1993 formula.
    """
    iu = 1j * u
    b = kappa - rho * xi * iu
    d = np.sqrt(b * b + xi**2 * (iu + u * u))
    g = (b - d) / (b + d)
    e = np.exp(-d * T)
    C = kappa * theta / xi**2 * ((b - d) * T - 2.0 * np.log((1.0 - g * e) / (1.0 - g)))
    D = (b - d) / xi**2 * (1.0 - e) / (1.0 - g * e)
    return np.exp(C + D * v0)


def heston_price(F, K, T, r, v0, kappa, theta, xi, rho, option_type="call"):
    """
    Heston price of a European option on a future:  call = exp(-rT) * (F * P1 - K * P2)
    P2: probability of finishing in the money; P1: the same, weighted by the futures price.
    Both come from integrating the characteristic function (Fourier inversion).
    The put follows from put-call parity, which is model-free.
    """
    _check_option_type(option_type)
    k = np.log(K / F)

    def integrand_p1(u):
        return np.real(np.exp(-1j * u * k) * heston_char_func(u - 1j, T, v0, kappa, theta, xi, rho) / (1j * u))

    def integrand_p2(u):
        return np.real(np.exp(-1j * u * k) * heston_char_func(u, T, v0, kappa, theta, xi, rho) / (1j * u))

    P1 = 0.5 + quad(integrand_p1, 1e-8, 500.0, limit=500)[0] / np.pi
    P2 = 0.5 + quad(integrand_p2, 1e-8, 500.0, limit=500)[0] / np.pi
    call = np.exp(-r * T) * (F * P1 - K * P2)
    if option_type == "call":
        return float(call)
    return float(call - np.exp(-r * T) * (F - K))


# ---------------------------------------------------------------------------
# Average price options (Phase 4)
# ---------------------------------------------------------------------------

def apo_levy(F, K, sigma, remaining_times, n_total, fixed_sum=0.0):
    """
    Turnbull-Wakeman / Levy moment-matching price and delta of an average price CALL on a future
    (driftless futures, zero rate). Vectorised over F and fixed_sum (e.g. one value per path).

    F                current futures price (number or array)
    K                strike
    sigma            volatility (constant, GBM)
    remaining_times  1-D array: years from now to each fixing still to come (all > 0)
    n_total          total number of fixings in the average
    fixed_sum        sum of the fixings already printed (number or array, same shape as F)

    Method: the not-yet-fixed sum S has mean m1 = n_rem * F and second moment
    m2 = F^2 * sum_i sum_j exp(sigma^2 * min(t_i, t_j)). S is treated as lognormal with these moments,
    giving an effective volatility. The option pays when S exceeds the adjusted strike
    K* = n_total * K - fixed_sum, so price = Black-76(m1, K*) / n_total.
    If K* <= 0 the payoff is certain: price = (fixed_sum + m1) / n_total - K, delta = n_rem / n_total.

    Returns (price, delta) arrays.
    """
    F = np.asarray(F, dtype=float)
    fixed_sum = np.broadcast_to(np.asarray(fixed_sum, dtype=float), F.shape)
    t = np.asarray(remaining_times, dtype=float)
    n_rem = len(t)
    if n_rem == 0:
        return np.maximum(fixed_sum / n_total - K, 0.0), np.zeros_like(F)

    s2 = np.exp(sigma**2 * np.minimum.outer(t, t)).sum()          # m2 = F^2 * s2
    T_eff = t.max()
    sig_eff = np.sqrt(np.log(s2 / n_rem**2) / T_eff)               # effective vol of the remaining sum
    m1 = n_rem * F
    K_star = n_total * K - fixed_sum
    certain = K_star <= 0
    K_safe = np.where(certain, 1.0, K_star)
    vol_sqrt_t = sig_eff * np.sqrt(T_eff)
    d1 = (np.log(m1 / K_safe) + 0.5 * vol_sqrt_t**2) / vol_sqrt_t
    d2 = d1 - vol_sqrt_t
    option_value = m1 * norm.cdf(d1) - K_safe * norm.cdf(d2)
    price = np.where(certain, (fixed_sum + m1) / n_total - K, option_value / n_total)
    delta = np.where(certain, n_rem / n_total, n_rem * norm.cdf(d1) / n_total)
    return price, delta


def apo_itm_probability(F, K, sigma, remaining_times, n_total, fixed_sum=0.0):
    """Levy probability that the average finishes in the money (N(d2) on the adjusted strike; 1 if certain)."""
    F = np.asarray(F, dtype=float)
    fixed_sum = np.broadcast_to(np.asarray(fixed_sum, dtype=float), F.shape)
    t = np.asarray(remaining_times, dtype=float)
    n_rem = len(t)
    if n_rem == 0:
        return (fixed_sum / n_total > K).astype(float)
    s2 = np.exp(sigma**2 * np.minimum.outer(t, t)).sum()
    T_eff = t.max()
    vol_sqrt_t = np.sqrt(np.log(s2 / n_rem**2) / T_eff) * np.sqrt(T_eff)
    K_star = n_total * K - fixed_sum
    certain = K_star <= 0
    K_safe = np.where(certain, 1.0, K_star)
    d2 = (np.log(n_rem * F / K_safe) - 0.5 * vol_sqrt_t**2) / vol_sqrt_t
    return np.where(certain, 1.0, norm.cdf(d2))


if __name__ == "__main__":
    # Self-check of the Levy average-price pricer: vs Monte Carlo, vs vanilla, and the roll-off of delta.
    from src.simulate import simulate_gbm_paths

    F0, sigma, n_fix = 100.0, 0.30, 30
    T = n_fix / 252
    times_all = np.arange(1, n_fix + 1) / 252                          # fixings at the end of days 1..30

    print("1) Average price call at inception: Levy approximation vs Monte Carlo (200,000 GBM paths)")
    paths = simulate_gbm_paths(F0, sigma, T, n_fix, 200_000)
    avg = paths[:, 1:].mean(axis=1)                                    # average of the 30 daily fixings
    for K in (90.0, 95.0, 100.0, 105.0, 110.0):
        payoff = np.maximum(avg - K, 0.0)
        mc, se = payoff.mean(), payoff.std(ddof=1) / np.sqrt(len(payoff))
        levy, _ = apo_levy(F0, K, sigma, times_all, n_fix)
        levy = float(levy)
        print(f"   K = {K:>5.0f}: Levy {levy:.4f}  MC {mc:.4f} +/- {se:.4f}  gap {levy - mc:+.4f} "
              f"({100 * (levy - mc) / mc:+.2f}% of price)")

    print("\n2) At-the-money: average price call vs vanilla call (same 30 days, same 30% vol)")
    apo_atm = float(apo_levy(F0, 100.0, sigma, times_all, n_fix)[0])
    vanilla_atm = float(black76_price(F0, 100.0, T, 0.0, sigma))
    eff = sigma * np.sqrt((n_fix + 1) * (2 * n_fix + 1) / (6 * n_fix**2))
    print(f"   APO {apo_atm:.4f}  vanilla {vanilla_atm:.4f}  ratio {apo_atm / vanilla_atm:.2f}   "
          f"(rule of thumb: effective vol ~ sigma/sqrt(3) = {eff:.1%})")

    print("\n3) Roll-off: Levy delta through the month for a path that stays flat at F (strike 100)")
    print(f"   {'fixings done':>12} {'F=110 (ITM)':>12} {'F=100 (ATM)':>12} {'F=90 (OTM)':>12} {'(30-k)/30':>10}")
    for k in (0, 5, 10, 15, 20, 25, 29):
        remaining = times_all[k:] - k / 252
        row = []
        for F_flat in (110.0, 100.0, 90.0):
            _, d = apo_levy(F_flat, 100.0, sigma, remaining, n_fix, fixed_sum=F_flat * k)
            row.append(float(d))
        print(f"   {k:>12} {row[0]:>12.4f} {row[1]:>12.4f} {row[2]:>12.4f} {(n_fix - k) / n_fix:>10.4f}")