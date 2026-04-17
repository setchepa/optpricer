"""No-arbitrage bounds validation for European option prices and Greeks.

Validates that computed prices satisfy classical no-arbitrage conditions
and that Greeks obey their analytical sign constraints.
"""

import numpy as np


def check_bounds(price: float, S: float, K: float, T: float,
                 r: float, q: float, option_type: str) -> dict:
    """Verify that price satisfies no-arbitrage bounds for a European option.

    Args:
        price: Computed option price.
        S: Spot price (or forward price for futures models).
        K: Strike price.
        T: Time to expiry in years.
        r: Risk-free rate (decimal).
        q: Continuous dividend yield (decimal).
        option_type: "call" or "put".

    Returns:
        Dict with keys: valid, violations, bounds.
    """
    pv_K = K * np.exp(-r * T)
    pv_S = S * np.exp(-q * T)

    violations = []
    bounds = {}

    # Bound 1: Non-negativity
    bounds["lower_non_negative"] = 0.0
    if price < -1e-8:
        violations.append(f"price {price:.6f} is negative")

    if option_type == "call":
        # Bound 2: Call <= S*exp(-q*T)
        bounds["upper_call"] = round(pv_S, 8)
        if price > pv_S + 1e-8:
            violations.append(
                f"call price {price:.6f} exceeds S*exp(-qT) = {pv_S:.6f}")

        # Bound 3: Call >= max(0, S*exp(-q*T) - K*exp(-r*T))
        lower_call = max(0.0, pv_S - pv_K)
        bounds["lower_call"] = round(lower_call, 8)
        if price < lower_call - 1e-8:
            violations.append(
                f"call price {price:.6f} below lower bound {lower_call:.6f}")
    else:
        # Bound 2: Put <= K*exp(-r*T)
        bounds["upper_put"] = round(pv_K, 8)
        if price > pv_K + 1e-8:
            violations.append(
                f"put price {price:.6f} exceeds K*exp(-rT) = {pv_K:.6f}")

        # Bound 3: Put >= max(0, K*exp(-r*T) - S*exp(-q*T))
        lower_put = max(0.0, pv_K - pv_S)
        bounds["lower_put"] = round(lower_put, 8)
        if price < lower_put - 1e-8:
            violations.append(
                f"put price {price:.6f} below lower bound {lower_put:.6f}")

    return {
        "valid": len(violations) == 0,
        "violations": violations,
        "bounds": bounds,
    }


def check_bounds_bachelier(price: float, F: float, K: float,
                           T: float, r: float, option_type: str) -> dict:
    """No-arbitrage bounds for Bachelier (normal) model.

    F can be negative (the model's purpose). Non-negativity and lower
    bounds are the main enforceable constraints.

    Args:
        price: Computed option price.
        F: Forward price (can be negative).
        K: Strike price (can be negative).
        T: Time to expiry in years.
        r: Risk-free rate (decimal).
        option_type: "call" or "put".

    Returns:
        Dict with keys: valid, violations, bounds.
    """
    violations = []
    pv_fwd_diff = (F - K) * np.exp(-r * T)

    bounds = {}
    bounds["lower_non_negative"] = 0.0

    if price < -1e-8:
        violations.append(f"price {price:.6f} is negative")

    if option_type == "call":
        lower = max(0.0, pv_fwd_diff)
        bounds["lower_call"] = round(lower, 8)
        if price < lower - 1e-8:
            violations.append(
                f"call price {price:.6f} below lower bound {lower:.6f} "
                f"= max(0, (F-K)*exp(-rT))")
    else:
        lower = max(0.0, -pv_fwd_diff)
        bounds["lower_put"] = round(lower, 8)
        if price < lower - 1e-8:
            violations.append(
                f"put price {price:.6f} below lower bound {lower:.6f} "
                f"= max(0, (K-F)*exp(-rT))")

    return {
        "valid": len(violations) == 0,
        "violations": violations,
        "bounds": bounds,
    }


def check_greeks_bounds(greeks: dict, option_type: str) -> dict:
    """Verify that computed Greeks satisfy analytical sign constraints.

    Checks:
        delta: (0, 1) for call, (-1, 0) for put
        gamma: > 0 always
        vega:  > 0 always

    Args:
        greeks: Dict with delta, gamma, vega keys.
        option_type: "call" or "put".

    Returns:
        Dict with keys: valid, violations.
    """
    violations = []

    delta = greeks.get("delta")
    gamma = greeks.get("gamma")
    vega = greeks.get("vega")

    if delta is not None:
        if option_type == "call" and not (0 <= delta <= 1 + 1e-8):
            violations.append(f"call delta {delta:.6f} outside [0, 1]")
        if option_type == "put" and not (-1 - 1e-8 <= delta <= 0 + 1e-8):
            violations.append(f"put delta {delta:.6f} outside [-1, 0]")

    if gamma is not None and gamma < -1e-8:
        violations.append(f"gamma {gamma:.6f} is negative")

    if vega is not None and vega < -1e-8:
        violations.append(f"vega {vega:.6f} is negative")

    theta = greeks.get("theta")
    if theta is not None:
        if option_type == "call" and theta > 1e-6:
            violations.append(
                f"call theta {theta:.6f} is positive — "
                f"expected negative (time decay) for European calls"
            )
        if option_type == "put" and theta > 0.10:
            violations.append(
                f"put theta {theta:.6f} exceeds 0.10 — "
                f"verify this is a deep ITM put with high interest rate"
            )

    return {
        "valid": len(violations) == 0,
        "violations": violations,
    }
