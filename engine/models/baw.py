"""Barone-Adesi-Whaley (1987) quadratic approximation for American options.

Decomposes the American price as European + early exercise premium.
Industry standard closed-form approximation — no trees or Monte Carlo.
"""

import numpy as np
from scipy.stats import norm
from scipy.optimize import brentq

from ..utils import check_finite, greeks_degenerate_response
from .black_scholes import bs_price, _d1_d2


def baw_price(S: float, K: float, T: float, r: float,
              sigma: float, q: float = 0.0,
              option_type: str = "call") -> float:
    """Compute American option price using BAW quadratic approximation.

    Reduces to European BS when q=0 for calls or T->0.

    Args:
        S: Spot price.
        K: Strike price.
        T: Time to expiry (years).
        r: Risk-free rate (continuously compounded).
        sigma: Volatility (annualized).
        q: Dividend yield (continuously compounded).
        option_type: "call" or "put".

    Returns:
        American option price.
    """
    if T <= 1e-10 or sigma <= 1e-6:
        return max(0.0, (S - K) if option_type == "call" else (K - S))

    euro_price = bs_price(S, K, T, r, sigma, q, option_type)
    intrinsic = max(0.0, (S - K) if option_type == "call" else (K - S))

    # For calls with q=0: no early exercise premium
    if option_type == "call" and q < 1e-8:
        return euro_price

    # Quadratic approximation parameters
    M = 2 * r / sigma**2
    N_param = 2 * (r - q) / sigma**2
    k = 1 - np.exp(-r * T)

    if option_type == "call":
        q2 = (-(N_param - 1) + np.sqrt(
            (N_param - 1)**2 + 4 * M / k)) / 2

        def equation_call(S_star):
            d1s, _ = _d1_d2(S_star, K, T, r, sigma, q)
            lhs = bs_price(S_star, K, T, r, sigma, q, "call") - (S_star - K)
            rhs = (1 - np.exp(-q * T) * norm.cdf(d1s)) * S_star / q2
            return lhs - rhs

        try:
            S_star = brentq(equation_call, K,
                            K * np.exp(10 * sigma * np.sqrt(T)),
                            xtol=1e-6, maxiter=200)
        except ValueError:
            return max(euro_price, intrinsic)

        if S >= S_star:
            return S - K
        else:
            d1_star, _ = _d1_d2(S_star, K, T, r, sigma, q)
            A2 = (S_star / q2) * (
                1 - np.exp(-q * T) * norm.cdf(d1_star))
            return max(euro_price + A2 * (S / S_star) ** q2, intrinsic)

    else:  # put
        q1 = (-(N_param - 1) - np.sqrt(
            (N_param - 1)**2 + 4 * M / k)) / 2

        def equation_put(S_star):
            d1s, _ = _d1_d2(S_star, K, T, r, sigma, q)
            lhs = bs_price(S_star, K, T, r, sigma, q, "put") - (K - S_star)
            rhs = -(1 - np.exp(-q * T) * norm.cdf(-d1s)) * S_star / q1
            return lhs - rhs

        try:
            S_star = brentq(equation_put,
                            max(K * np.exp(-10 * sigma * np.sqrt(T)), 1e-4),
                            K, xtol=1e-6, maxiter=200)
        except ValueError:
            return max(euro_price, intrinsic)

        if S <= S_star:
            return K - S
        else:
            d1_star, _ = _d1_d2(S_star, K, T, r, sigma, q)
            A1 = -(S_star / q1) * (
                1 - np.exp(-q * T) * norm.cdf(-d1_star))
            return max(euro_price + A1 * (S / S_star) ** q1, intrinsic)


def baw_price_safe(S: float, K: float, T: float, r: float,
                   sigma: float, q: float = 0.0,
                   option_type: str = "call") -> dict:
    """Safe wrapper for baw_price with validation.

    .. deprecated::
        BAW is deprecated. Use model='crr' for reliable American pricing.
    """
    import warnings
    warnings.warn(
        "BAW (Barone-Adesi-Whaley) is deprecated. Use model='crr' instead "
        "for reliable American option pricing. The quadratic approximation "
        "fails to find S* for many parameter combinations.",
        DeprecationWarning, stacklevel=2,
    )
    for name, val in [("S", S), ("K", K), ("T", T), ("r", r),
                      ("sigma", sigma), ("q", q)]:
        check_finite(val, name)
    if S <= 0:
        raise ValueError("S must be positive")
    if K <= 0:
        raise ValueError("K must be positive")
    if T < 0:
        raise ValueError("T must be >= 0")
    if sigma > 20.0:
        raise ValueError("sigma > 20 is likely a units error")
    if option_type not in ("call", "put"):
        raise ValueError(f"option_type must be 'call' or 'put'")

    if T < 1e-10 or sigma < 1e-6:
        intrinsic = max(0.0, (S - K) if option_type == "call" else (K - S))
        return {
            "price": round(intrinsic, 8),
            "european_price": round(intrinsic, 8),
            "early_exercise_premium": 0.0,
            "intrinsic": round(intrinsic, 8),
            "time_value": 0.0,
            "model": "baw_american",
            "degenerate": True,
        }

    price = baw_price(S, K, T, r, sigma, q, option_type)
    euro = bs_price(S, K, T, r, sigma, q, option_type)

    if option_type == "call":
        intrinsic = max(0.0,
                        S * np.exp(-q * T) - K * np.exp(-r * T))
    else:
        intrinsic = max(0.0,
                        K * np.exp(-r * T) - S * np.exp(-q * T))

    return {
        "price": round(price, 8),
        "european_price": round(euro, 8),
        "early_exercise_premium": round(max(0.0, price - euro), 8),
        "intrinsic": round(max(0.0, intrinsic), 8),
        "time_value": round(max(0.0, price - intrinsic), 8),
        "model": "baw_american",
        "degenerate": False,
    }


def baw_greeks(S: float, K: float, T: float, r: float,
               sigma: float, q: float = 0.0,
               option_type: str = "call") -> dict:
    """Greeks for BAW American options via central finite differences.

    No closed-form BAW Greeks exist. Step sizes balance truncation
    error vs floating-point cancellation.

    Args:
        S, K, T, r, sigma, q, option_type: Same as baw_price.

    Returns:
        Dict with price, delta, gamma, theta, vega, rho, model, degenerate.

    .. deprecated::
        BAW is deprecated. Use model='crr' for reliable American pricing.
    """
    import warnings
    warnings.warn(
        "BAW (Barone-Adesi-Whaley) is deprecated. Use model='crr' instead.",
        DeprecationWarning, stacklevel=2,
    )
    for name, val in [("S", S), ("K", K), ("T", T), ("r", r),
                      ("sigma", sigma), ("q", q)]:
        check_finite(val, name)

    if T < 1e-10 or sigma < 1e-6:
        intrinsic = max(0.0, (S - K) if option_type == "call" else (K - S))
        resp = greeks_degenerate_response(
            price=intrinsic, intrinsic=intrinsic, option_type=option_type)
        resp["model"] = "baw_american"
        return resp

    price = baw_price(S=S, K=K, T=T, r=r, sigma=sigma,
                      q=q, option_type=option_type)

    h_S = S * 0.001
    h_sigma = 0.0001
    h_r = 0.0001
    h_T = 1 / 365

    def p(S_=S, sigma_=sigma, T_=T, r_=r):
        return baw_price(S=S_, K=K, T=max(T_, 1e-10), r=r_,
                         sigma=sigma_, q=q, option_type=option_type)

    delta = (p(S_=S + h_S) - p(S_=S - h_S)) / (2 * h_S)
    gamma = (p(S_=S + h_S) - 2 * price + p(S_=S - h_S)) / (h_S ** 2)
    vega = (p(sigma_=sigma + h_sigma) - p(sigma_=sigma - h_sigma)) \
           / (2 * h_sigma) / 100

    if T > h_T * 2:
        theta = (p(T_=T + h_T) - p(T_=T - h_T)) / (2 * h_T) * (-1 / 365)
    else:
        theta = (p(T_=T + h_T) - price) / h_T * (-1 / 365)

    rho = (p(r_=r + h_r) - p(r_=r - h_r)) / (2 * h_r) / 100

    return {
        "price": round(price, 8),
        "delta": round(float(delta), 8),
        "gamma": round(float(gamma), 8),
        "theta": round(float(theta), 8),
        "vega": round(float(vega), 8),
        "rho": round(float(rho), 8),
        "model": "baw_american",
        "degenerate": False,
    }
