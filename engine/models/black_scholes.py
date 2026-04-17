"""Black-Scholes-Merton model for equity and ETF options.

Implements the Merton (1973) extension with continuous dividend yield q.
All Greek formulas are closed-form analytical expressions.
"""

import numpy as np
from scipy.stats import norm

from ..utils import check_finite, greeks_degenerate_response


def _d1_d2(S: float, K: float, T: float, r: float, sigma: float,
           q: float) -> tuple[float, float]:
    """Compute d1 and d2 standardized log-moneyness terms.

    Args:
        S: Spot price of the underlying.
        K: Strike price.
        T: Time to expiry in years.
        r: Risk-free interest rate (annualized, decimal).
        sigma: Volatility (annualized, decimal).
        q: Continuous dividend yield (annualized, decimal).

    Returns:
        Tuple (d1, d2).
    """
    sqrt_T = np.sqrt(T)
    d1 = (np.log(S / K) + (r - q + 0.5 * sigma ** 2) * T) / (sigma * sqrt_T)
    d2 = d1 - sigma * sqrt_T
    return d1, d2


def bs_price(S: float, K: float, T: float, r: float, sigma: float,
             q: float = 0.0, option_type: str = "call") -> float:
    """Compute Black-Scholes-Merton option price.

    Pure formula with no input validation or edge-case guards.

    Args:
        S: Spot price.
        K: Strike price.
        T: Time to expiry in years.
        r: Risk-free rate (decimal).
        sigma: Volatility (decimal).
        q: Continuous dividend yield (decimal).
        option_type: "call" or "put".

    Returns:
        Option price as a float.
    """
    d1, d2 = _d1_d2(S, K, T, r, sigma, q)
    if option_type == "call":
        return S * np.exp(-q * T) * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
    else:
        return K * np.exp(-r * T) * norm.cdf(-d2) - S * np.exp(-q * T) * norm.cdf(-d1)


def bs_price_safe(S: float, K: float, T: float, r: float, sigma: float,
                  q: float = 0.0, option_type: str = "call") -> dict:
    """Compute BSM price with input validation and degenerate-case handling.

    Args:
        S: Spot price (must be > 0).
        K: Strike price (must be > 0).
        T: Time to expiry in years (must be >= 0).
        r: Risk-free rate (decimal).
        sigma: Volatility (decimal, must be <= 20.0).
        q: Continuous dividend yield (decimal).
        option_type: "call" or "put".

    Returns:
        Dict with keys: price, intrinsic, time_value, model, degenerate.
    """
    for pname, pval in [("S", S), ("K", K), ("T", T), ("r", r),
                         ("sigma", sigma), ("q", q)]:
        check_finite(pval, pname)
    if option_type not in ("call", "put"):
        raise ValueError(f"option_type must be 'call' or 'put', got '{option_type}'")
    if S <= 0:
        raise ValueError(f"Spot price S must be positive, got {S}")
    if K <= 0:
        raise ValueError(f"Strike price K must be positive, got {K}")
    if T < 0:
        raise ValueError(f"Time to expiry T must be non-negative, got {T}")
    if sigma > 20.0:
        raise ValueError(
            f"Volatility sigma={sigma} exceeds 20.0 — did you pass a percentage "
            f"(e.g. 25) instead of a decimal (0.25)?"
        )

    discount_S = S * np.exp(-q * T)
    discount_K = K * np.exp(-r * T)

    if option_type == "call":
        intrinsic = max(0.0, discount_S - discount_K)
    else:
        intrinsic = max(0.0, discount_K - discount_S)

    # Degenerate cases
    if T < 1e-10 or sigma < 1e-6:
        return {
            "price": round(intrinsic, 8),
            "intrinsic": round(intrinsic, 8),
            "time_value": 0.0,
            "model": "black_scholes_merton",
            "degenerate": True,
        }

    price = bs_price(S, K, T, r, sigma, q, option_type)
    price = round(price, 8)
    intrinsic = round(intrinsic, 8)
    time_value = round(max(0.0, price - intrinsic), 8)

    return {
        "price": price,
        "intrinsic": intrinsic,
        "time_value": time_value,
        "model": "black_scholes_merton",
        "degenerate": False,
    }


def bs_greeks(S: float, K: float, T: float, r: float, sigma: float,
              q: float = 0.0, option_type: str = "call",
              second_order: bool = False) -> dict:
    """Compute closed-form Greeks for the BSM model.

    Args:
        S: Spot price.
        K: Strike price.
        T: Time to expiry in years.
        r: Risk-free rate (decimal).
        sigma: Volatility (decimal).
        q: Continuous dividend yield (decimal).
        option_type: "call" or "put".
        second_order: If True, include vanna, volga, and charm.

    Returns:
        Dict with keys: price, delta, gamma, theta, vega, rho, model,
        and optionally vanna, volga, charm.
        - theta is per calendar day (divided by 365)
        - vega is per 1 vol point (divided by 100)
        - rho is per 1% rate move (divided by 100)
    """
    for pname, pval in [("S", S), ("K", K), ("T", T), ("r", r),
                         ("sigma", sigma), ("q", q)]:
        check_finite(pval, pname)

    if T < 1e-10 or sigma < 1e-6:
        safe = bs_price_safe(S=S, K=K, T=T, r=r, sigma=sigma,
                             q=q, option_type=option_type)
        resp = greeks_degenerate_response(
            price=safe["price"], intrinsic=safe["intrinsic"],
            option_type=option_type)
        resp["model"] = "black_scholes_merton"
        return resp

    d1, d2 = _d1_d2(S, K, T, r, sigma, q)
    sqrt_T = np.sqrt(T)

    N = norm.cdf
    n = norm.pdf

    exp_qT = np.exp(-q * T)
    exp_rT = np.exp(-r * T)
    n_d1 = n(d1)

    # Price
    price = bs_price(S, K, T, r, sigma, q, option_type)

    # Delta
    if option_type == "call":
        delta = exp_qT * N(d1)
    else:
        delta = exp_qT * (N(d1) - 1)

    # Gamma (same for call and put)
    gamma = exp_qT * n_d1 / (S * sigma * sqrt_T)

    # Vega (per 1 vol point)
    vega = S * exp_qT * n_d1 * sqrt_T / 100.0

    # Theta (per calendar day)
    common_theta = -S * exp_qT * n_d1 * sigma / (2.0 * sqrt_T)
    if option_type == "call":
        theta = (common_theta
                 - r * K * exp_rT * N(d2)
                 + q * S * exp_qT * N(d1)) / 365.0
    else:
        theta = (common_theta
                 + r * K * exp_rT * N(-d2)
                 - q * S * exp_qT * N(-d1)) / 365.0

    # Rho (per 1% rate move)
    if option_type == "call":
        rho = K * T * exp_rT * N(d2) / 100.0
    else:
        rho = -K * T * exp_rT * N(-d2) / 100.0

    result = {
        "price": round(price, 8),
        "delta": round(delta, 8),
        "gamma": round(gamma, 8),
        "theta": round(theta, 8),
        "vega": round(vega, 8),
        "rho": round(rho, 8),
        "model": "black_scholes_merton",
    }

    if second_order:
        # Vanna: d(delta)/d(sigma)
        vanna = -exp_qT * n_d1 * d2 / sigma

        # Volga: d(vega)/d(sigma)
        volga = S * exp_qT * n_d1 * sqrt_T * d1 * d2 / sigma

        # Charm: d(delta)/d(T)
        charm_common = exp_qT * n_d1 * (
            2.0 * (r - q) * T - d2 * sigma * sqrt_T
        ) / (2.0 * T * sigma * sqrt_T)
        if option_type == "call":
            charm = -q * exp_qT * N(d1) + charm_common
        else:
            charm = q * exp_qT * N(-d1) + charm_common

        result["vanna"] = round(vanna, 8)
        result["volga"] = round(volga, 8)
        result["charm"] = round(charm, 8)

    return result
