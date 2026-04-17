"""Shared utilities for the options pricing engine."""

import math


def check_finite(value: float, name: str) -> None:
    """Raise ValueError if value is NaN or infinite.

    Args:
        value: The numeric value to check.
        name: Parameter name for the error message.

    Raises:
        ValueError: If value is NaN, inf, or -inf.
    """
    if not math.isfinite(value):
        raise ValueError(
            f"{name} must be a finite number, got {value!r}"
        )


def greeks_degenerate_response(price: float, intrinsic: float,
                               option_type: str) -> dict:
    """Return analytically correct Greeks for expired or zero-vol options.

    At expiry or zero vol, the standard formulas divide by zero.
    These values are the correct limits.

    Args:
        price: The option price (intrinsic value).
        intrinsic: The intrinsic value.
        option_type: "call" or "put".

    Returns:
        Dict with price, delta, gamma, theta, vega, rho, degenerate, model.
    """
    is_itm = intrinsic > 1e-10
    if option_type == "call":
        delta = 1.0 if is_itm else 0.0
    else:
        delta = -1.0 if is_itm else 0.0

    return {
        "price": round(price, 8),
        "delta": delta,
        "gamma": 0.0,
        "theta": 0.0,
        "vega": 0.0,
        "rho": 0.0,
        "degenerate": True,
        "model": None,
    }
