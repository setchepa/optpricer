"""Black 76 model for options on futures and bond options.

The Black 76 model replaces the spot price S with the futures price F.
It is equivalent to BSM with q = r (carry terms cancel).
"""

import numpy as np
from scipy.stats import norm

from ..utils import check_finite, greeks_degenerate_response


def _d1_d2(F: float, K: float, T: float, sigma: float) -> tuple[float, float]:
    """Compute d1 and d2 for the Black 76 model.

    Args:
        F: Futures price.
        K: Strike price.
        T: Time to expiry in years.
        sigma: Volatility (decimal).

    Returns:
        Tuple (d1, d2).
    """
    sqrt_T = np.sqrt(T)
    d1 = (np.log(F / K) + 0.5 * sigma ** 2 * T) / (sigma * sqrt_T)
    d2 = d1 - sigma * sqrt_T
    return d1, d2


def b76_price(F: float, K: float, T: float, r: float, sigma: float,
              option_type: str = "call") -> float:
    """Compute Black 76 option price.

    Pure formula with no input validation.

    Args:
        F: Futures price.
        K: Strike price.
        T: Time to expiry in years.
        r: Risk-free rate (decimal).
        sigma: Volatility (decimal).
        option_type: "call" or "put".

    Returns:
        Option price as a float.
    """
    d1, d2 = _d1_d2(F, K, T, sigma)
    exp_rT = np.exp(-r * T)
    if option_type == "call":
        return exp_rT * (F * norm.cdf(d1) - K * norm.cdf(d2))
    else:
        return exp_rT * (K * norm.cdf(-d2) - F * norm.cdf(-d1))


def b76_price_safe(F: float, K: float, T: float, r: float, sigma: float,
                   option_type: str = "call") -> dict:
    """Compute Black 76 price with validation and degenerate-case handling.

    Args:
        F: Futures price (must be > 0).
        K: Strike price (must be > 0).
        T: Time to expiry in years (must be >= 0).
        r: Risk-free rate (decimal).
        sigma: Volatility (decimal).
        option_type: "call" or "put".

    Returns:
        Dict with keys: price, intrinsic, time_value, model, degenerate.
    """
    for pname, pval in [("F", F), ("K", K), ("T", T), ("r", r),
                         ("sigma", sigma)]:
        check_finite(pval, pname)
    if option_type not in ("call", "put"):
        raise ValueError(f"option_type must be 'call' or 'put', got '{option_type}'")
    if F <= 0:
        raise ValueError(f"Futures price F must be positive, got {F}")
    if K <= 0:
        raise ValueError(f"Strike price K must be positive, got {K}")
    if T < 0:
        raise ValueError(f"Time to expiry T must be non-negative, got {T}")
    if sigma > 20.0:
        raise ValueError(
            f"Volatility sigma={sigma} exceeds 20.0 — did you pass a percentage?"
        )

    exp_rT = np.exp(-r * T)
    if option_type == "call":
        intrinsic = max(0.0, (F - K) * exp_rT)
    else:
        intrinsic = max(0.0, (K - F) * exp_rT)

    if T < 1e-10 or sigma < 1e-6:
        return {
            "price": round(intrinsic, 8),
            "intrinsic": round(intrinsic, 8),
            "time_value": 0.0,
            "model": "black_76",
            "degenerate": True,
        }

    price = b76_price(F, K, T, r, sigma, option_type)
    price = round(price, 8)
    intrinsic = round(intrinsic, 8)
    time_value = round(max(0.0, price - intrinsic), 8)

    return {
        "price": price,
        "intrinsic": intrinsic,
        "time_value": time_value,
        "model": "black_76",
        "degenerate": False,
    }


def b76_greeks(F: float, K: float, T: float, r: float, sigma: float,
               option_type: str = "call",
               second_order: bool = False) -> dict:
    """Compute closed-form Greeks for the Black 76 model.

    Args:
        F: Futures price.
        K: Strike price.
        T: Time to expiry in years.
        r: Risk-free rate (decimal).
        sigma: Volatility (decimal).
        option_type: "call" or "put".
        second_order: If True, include vanna, volga, charm.

    Returns:
        Dict with keys: price, delta, gamma, theta, vega, rho, model.
        - delta is with respect to futures price F
        - theta is per calendar day (divided by 365)
        - vega is per 1 vol point (divided by 100)
        - rho is per 1% rate move (divided by 100)
    """
    for pname, pval in [("F", F), ("K", K), ("T", T), ("r", r),
                         ("sigma", sigma)]:
        check_finite(pval, pname)

    if T < 1e-10 or sigma < 1e-6:
        safe = b76_price_safe(F=F, K=K, T=T, r=r, sigma=sigma,
                              option_type=option_type)
        resp = greeks_degenerate_response(
            price=safe["price"], intrinsic=safe["intrinsic"],
            option_type=option_type)
        resp["model"] = "black_76"
        return resp

    d1, d2 = _d1_d2(F, K, T, sigma)
    sqrt_T = np.sqrt(T)

    N = norm.cdf
    n = norm.pdf

    exp_rT = np.exp(-r * T)
    n_d1 = n(d1)

    price = b76_price(F, K, T, r, sigma, option_type)

    # Delta w.r.t. F
    if option_type == "call":
        delta = exp_rT * N(d1)
    else:
        delta = exp_rT * (N(d1) - 1)

    # Gamma
    gamma = exp_rT * n_d1 / (F * sigma * sqrt_T)

    # Vega (per 1 vol point)
    vega = F * exp_rT * n_d1 * sqrt_T / 100.0

    # Theta (per calendar day)
    if option_type == "call":
        theta = (-F * exp_rT * n_d1 * sigma / (2.0 * sqrt_T)
                 - r * K * exp_rT * N(d2)
                 + r * F * exp_rT * N(d1)) / 365.0
    else:
        theta = (-F * exp_rT * n_d1 * sigma / (2.0 * sqrt_T)
                 + r * K * exp_rT * N(-d2)
                 - r * F * exp_rT * N(-d1)) / 365.0

    # Rho: -T * price / 100
    rho = -T * price / 100.0

    result = {
        "price": round(price, 8),
        "delta": round(delta, 8),
        "gamma": round(gamma, 8),
        "theta": round(theta, 8),
        "vega": round(vega, 8),
        "rho": round(rho, 8),
        "model": "black_76",
    }

    if second_order:
        vanna = -exp_rT * n_d1 * d2 / sigma
        volga = F * exp_rT * n_d1 * sqrt_T * d1 * d2 / sigma

        # Charm: d(delta)/d(T)
        # B76: dd1/dT = -d2/(2T) since the drift (r-q) is zero
        charm_dd1 = exp_rT * n_d1 * (-d2 / (2.0 * T))
        if option_type == "call":
            charm = -r * exp_rT * N(d1) + charm_dd1
        else:
            charm = r * exp_rT * N(-d1) + charm_dd1

        result["vanna"] = round(vanna, 8)
        result["volga"] = round(volga, 8)
        result["charm"] = round(charm, 8)

    return result
