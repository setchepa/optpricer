"""Bachelier (Normal) model for options pricing.

The underlying follows arithmetic Brownian motion, allowing negative prices.
Essential for SOFR options, natural gas spreads, and interest rate options
in low/negative rate environments.

sigma_n is the NORMAL volatility expressed in price terms (not log-returns).
This is a fundamentally different parameterization from Black-Scholes.
"""

import numpy as np
from scipy.stats import norm

from ..utils import check_finite, greeks_degenerate_response


def bachelier_price(F: float, K: float, T: float, r: float, sigma_n: float,
                    option_type: str = "call") -> float:
    """Compute Bachelier (normal model) option price.

    Pure formula with no input validation. F and K may be negative.

    Args:
        F: Forward price (can be negative).
        K: Strike price (can be negative).
        sigma_n: Normal volatility in price terms.
        T: Time to expiry in years.
        r: Risk-free rate (decimal).
        option_type: "call" or "put".

    Returns:
        Option price as a float.
    """
    sqrt_T = np.sqrt(T)
    d = (F - K) / (sigma_n * sqrt_T)
    exp_rT = np.exp(-r * T)

    if option_type == "call":
        return exp_rT * ((F - K) * norm.cdf(d) + sigma_n * sqrt_T * norm.pdf(d))
    else:
        return exp_rT * ((K - F) * norm.cdf(-d) + sigma_n * sqrt_T * norm.pdf(d))


def bachelier_price_safe(F: float, K: float, T: float, r: float, sigma_n: float,
                         option_type: str = "call") -> dict:
    """Compute Bachelier price with validation and degenerate-case handling.

    F and K are allowed to be negative (the whole point of this model).
    sigma_n must be positive; no upper-bound check since normal vol can be
    large in absolute price terms.

    Args:
        F: Forward price (any real number).
        K: Strike price (any real number).
        T: Time to expiry in years (must be >= 0).
        r: Risk-free rate (decimal).
        sigma_n: Normal volatility (must be > 0).
        option_type: "call" or "put".

    Returns:
        Dict with keys: price, intrinsic, time_value, model, degenerate.
    """
    for pname, pval in [("F", F), ("K", K), ("T", T), ("r", r),
                         ("sigma_n", sigma_n)]:
        check_finite(pval, pname)
    if option_type not in ("call", "put"):
        raise ValueError(f"option_type must be 'call' or 'put', got '{option_type}'")
    if T < 0:
        raise ValueError(f"Time to expiry T must be non-negative, got {T}")
    if sigma_n <= 0:
        raise ValueError(f"Normal volatility sigma_n must be positive, got {sigma_n}")

    exp_rT = np.exp(-r * T)
    if option_type == "call":
        intrinsic = max(0.0, (F - K) * exp_rT)
    else:
        intrinsic = max(0.0, (K - F) * exp_rT)

    if T < 1e-10:
        return {
            "price": round(intrinsic, 8),
            "intrinsic": round(intrinsic, 8),
            "time_value": 0.0,
            "model": "bachelier_normal",
            "degenerate": True,
        }

    price = bachelier_price(F, K, T, r, sigma_n, option_type)
    price = round(price, 8)
    intrinsic = round(intrinsic, 8)
    time_value = round(max(0.0, price - intrinsic), 8)

    return {
        "price": price,
        "intrinsic": intrinsic,
        "time_value": time_value,
        "model": "bachelier_normal",
        "degenerate": False,
    }


def bachelier_greeks(F: float, K: float, T: float, r: float, sigma_n: float,
                     option_type: str = "call") -> dict:
    """Compute closed-form Greeks for the Bachelier (normal) model.

    Args:
        F: Forward price (can be negative).
        K: Strike price (can be negative).
        T: Time to expiry in years.
        r: Risk-free rate (decimal).
        sigma_n: Normal volatility in price terms.
        option_type: "call" or "put".

    Returns:
        Dict with keys: price, delta, gamma, theta, vega, model.
        - theta is per calendar day (divided by 365)
        - vega is per 1 unit of normal vol (divided by 100)
    """
    for pname, pval in [("F", F), ("K", K), ("T", T), ("r", r),
                         ("sigma_n", sigma_n)]:
        check_finite(pval, pname)

    if T < 1e-10:
        safe = bachelier_price_safe(F=F, K=K, T=T, r=r, sigma_n=sigma_n,
                                    option_type=option_type)
        resp = greeks_degenerate_response(
            price=safe["price"], intrinsic=safe["intrinsic"],
            option_type=option_type)
        resp["model"] = "bachelier_normal"
        return resp

    sqrt_T = np.sqrt(T)
    d = (F - K) / (sigma_n * sqrt_T)
    exp_rT = np.exp(-r * T)
    n_d = norm.pdf(d)

    price = bachelier_price(F, K, T, r, sigma_n, option_type)

    # Delta
    if option_type == "call":
        delta = exp_rT * norm.cdf(d)
    else:
        delta = exp_rT * (norm.cdf(d) - 1)

    # Gamma (same for call and put)
    gamma = exp_rT * n_d / (sigma_n * sqrt_T)

    # Vega (per 1 unit of normal vol)
    vega = exp_rT * n_d * sqrt_T / 100.0

    # Theta (per calendar day)
    theta = (-exp_rT * sigma_n * n_d / (2.0 * sqrt_T) + r * price) / 365.0

    return {
        "price": round(price, 8),
        "delta": round(delta, 8),
        "gamma": round(gamma, 8),
        "theta": round(theta, 8),
        "vega": round(vega, 8),
        "model": "bachelier_normal",
    }
