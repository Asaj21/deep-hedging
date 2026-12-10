# File: src/pricing.py — replace entire file
"""
Option pricing for European options on futures.

Black-76 (Phases 0-2): price, delta, gamma, vega, theta. All accept numbers or NumPy arrays.
Heston (Phase 3): semi-closed-form price via the characteristic function.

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


if __name__ == "__main__":
    # Self-check of the Heston formula: Black-76 limit, agreement with Monte Carlo, and the smile.
    from src.simulate import simulate_heston_paths, implied_vol_black76

    F0, T = 100.0, 30 / 252
    v0, kappa, theta, xi = 0.09, 2.0, 0.09, 0.5
    strikes = (90.0, 100.0, 110.0)

    # 1) With almost no vol of vol and v0 = theta, Heston must collapse to Black-76 at sqrt(theta)
    print("1) Limit test: vol of vol 0.01, v0 = theta = 0.09 -> should match Black-76 at 30%")
    for K in strikes:
        h = heston_price(F0, K, T, 0.0, v0, kappa, theta, 0.01, -0.5)
        b = float(black76_price(F0, K, T, 0.0, 0.30))
        print(f"   K = {K:>5.0f}: Heston {h:.5f}  Black-76 {b:.5f}  gap {abs(h - b):.1e}")

    # 2) Closed form vs Monte Carlo (200,000 paths, 8 substeps a day), both correlations
    print("\n2) Closed form vs Monte Carlo (z = gap in standard errors)")
    for rho in (-0.5, 0.3):
        paths, _ = simulate_heston_paths(F0, v0, kappa, theta, xi, rho, T, 30, 200_000)
        F_T = paths[:, -1]
        for K in strikes:
            payoff = np.maximum(F_T - K, 0.0)
            mc, se = payoff.mean(), payoff.std(ddof=1) / np.sqrt(len(payoff))
            cf = heston_price(F0, K, T, 0.0, v0, kappa, theta, xi, rho)
            print(f"   rho {rho:+.1f}, K = {K:>5.0f}: closed form {cf:.4f}  MC {mc:.4f} +/- {se:.4f}  z = {(mc - cf) / se:+.2f}")

    # 3) The closed form's own smile
    print("\n3) Implied vol smile from the closed form")
    for rho in (-0.5, 0.3):
        vols = [implied_vol_black76(heston_price(F0, K, T, 0.0, v0, kappa, theta, xi, rho), F0, K, T, 0.0)
                for K in (90.0, 95.0, 100.0, 105.0, 110.0)]
        print(f"   rho {rho:+.1f}: " + "  ".join(f"K{K:.0f} {v:.2%}" for K, v in zip((90, 95, 100, 105, 110), vols)))