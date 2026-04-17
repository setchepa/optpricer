"""Put-call parity validation for all three pricing models.

Used internally as a sanity check in tests and optionally exposed
in the API response metadata.
"""

import numpy as np


def check_pcp_bs(call_price: float, put_price: float, S: float, K: float,
                 T: float, r: float, q: float = 0.0,
                 tol: float = 1e-4) -> dict:
    """Check put-call parity for Black-Scholes-Merton model.

    PCP: C - P = S*exp(-q*T) - K*exp(-r*T)

    Args:
        call_price: Observed or computed call price.
        put_price: Observed or computed put price.
        S: Spot price.
        K: Strike price.
        T: Time to expiry in years.
        r: Risk-free rate (decimal).
        q: Continuous dividend yield (decimal).
        tol: Tolerance for parity check.

    Returns:
        Dict with keys: holds, lhs, rhs, error.
    """
    lhs = call_price - put_price
    rhs = S * np.exp(-q * T) - K * np.exp(-r * T)
    error = abs(lhs - rhs)
    return {
        "holds": error <= tol,
        "lhs": round(lhs, 8),
        "rhs": round(rhs, 8),
        "error": round(error, 8),
    }


def check_pcp_b76(call_price: float, put_price: float, F: float, K: float,
                  T: float, r: float, tol: float = 1e-4) -> dict:
    """Check put-call parity for Black 76 model.

    PCP: C - P = exp(-r*T) * (F - K)

    Args:
        call_price: Observed or computed call price.
        put_price: Observed or computed put price.
        F: Futures price.
        K: Strike price.
        T: Time to expiry in years.
        r: Risk-free rate (decimal).
        tol: Tolerance for parity check.

    Returns:
        Dict with keys: holds, lhs, rhs, error.
    """
    lhs = call_price - put_price
    rhs = np.exp(-r * T) * (F - K)
    error = abs(lhs - rhs)
    return {
        "holds": error <= tol,
        "lhs": round(lhs, 8),
        "rhs": round(rhs, 8),
        "error": round(error, 8),
    }


def check_pcp_bachelier(call_price: float, put_price: float, F: float,
                        K: float, T: float, r: float,
                        tol: float = 1e-4) -> dict:
    """Check put-call parity for Bachelier (normal) model.

    PCP: C - P = exp(-r*T) * (F - K)
    Same structure as Black 76 parity.

    Args:
        call_price: Observed or computed call price.
        put_price: Observed or computed put price.
        F: Forward price.
        K: Strike price.
        T: Time to expiry in years.
        r: Risk-free rate (decimal).
        tol: Tolerance for parity check.

    Returns:
        Dict with keys: holds, lhs, rhs, error.
    """
    lhs = call_price - put_price
    rhs = np.exp(-r * T) * (F - K)
    error = abs(lhs - rhs)
    return {
        "holds": error <= tol,
        "lhs": round(lhs, 8),
        "rhs": round(rhs, 8),
        "error": round(error, 8),
    }
