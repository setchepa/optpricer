"""Unified dispatcher — single entry point routing to all pricing models.

This is the interface the FastAPI layer calls. It never imports individual
model files directly.
"""

from .models.black_scholes import bs_price_safe, bs_greeks
from .models.black76 import b76_price_safe, b76_greeks
from .models.bachelier import bachelier_price_safe, bachelier_greeks
from .iv_solver import solve_iv
from .iv_solver_vectorized import solve_iv_batch_vec
from .bounds import check_bounds, check_bounds_bachelier, check_greeks_bounds
from .validation import validate_params


def price(params: dict) -> dict:
    """Route a pricing request to the appropriate model.

    Args:
        params: Dict with keys:
            model: "bs", "black76", or "bachelier"
            option_type: "call" or "put"
            Plus model-specific inputs (S, K, T, r, sigma, q for BS, etc.)

    Returns:
        Dict with price, intrinsic, time_value, model, degenerate.
    """
    model = params.get("model", "bs")
    params = validate_params(params, model, "price")
    option_type = params["option_type"]

    match model:
        case "bs":
            result = bs_price_safe(
                S=params["S"], K=params["K"], T=params["T"],
                r=params["r"], sigma=params["sigma"],
                q=params.get("q", 0.0), option_type=option_type,
            )
        case "black76":
            result = b76_price_safe(
                F=params["F"], K=params["K"], T=params["T"],
                r=params["r"], sigma=params["sigma"],
                option_type=option_type,
            )
        case "bachelier":
            result = bachelier_price_safe(
                F=params["F"], K=params["K"], T=params["T"],
                r=params["r"], sigma_n=params["sigma_n"],
                option_type=option_type,
            )
        case "baw":
            import warnings
            warnings.warn(
                "model='baw' is deprecated. Routing to model='crr'.",
                DeprecationWarning, stacklevel=2,
            )
            from .models.crr import crr_price_safe as _crr_safe
            result = _crr_safe(
                S=params["S"], K=params["K"], T=params["T"],
                r=params["r"], sigma=params["sigma"],
                q=params.get("q", 0.0), option_type=option_type,
                N=params.get("N", 150),
            )
        case "crr":
            from .models.crr import crr_price_safe
            result = crr_price_safe(
                S=params["S"], K=params["K"], T=params["T"],
                r=params["r"], sigma=params["sigma"],
                q=params.get("q", 0.0), option_type=option_type,
                N=params.get("N", 150),
            )

    # Attach no-arbitrage bounds check (model-specific)
    if model == "bachelier":
        result["bounds_check"] = check_bounds_bachelier(
            price=result["price"], F=params["F"], K=params["K"],
            T=params["T"], r=params["r"], option_type=option_type,
        )
    else:
        S_or_F = params.get("S", params.get("F"))
        result["bounds_check"] = check_bounds(
            price=result["price"], S=S_or_F, K=params["K"],
            T=params["T"], r=params["r"], q=params.get("q", 0.0),
            option_type=option_type,
        )
    return result


def greeks(params: dict) -> dict:
    """Route a Greeks request to the appropriate model.

    Args:
        params: Dict with model-specific inputs plus:
            model: "bs", "black76", or "bachelier"
            option_type: "call" or "put"
            second_order: bool (optional, BS and B76 only)

    Returns:
        Dict with price, delta, gamma, theta, vega, rho, model,
        and optionally second-order Greeks.
    """
    model = params.get("model", "bs")
    params = validate_params(params, model, "greeks")
    option_type = params["option_type"]
    second_order = params.get("second_order", False)

    match model:
        case "bs":
            result = bs_greeks(
                S=params["S"], K=params["K"], T=params["T"],
                r=params["r"], sigma=params["sigma"],
                q=params.get("q", 0.0), option_type=option_type,
                second_order=second_order,
            )
        case "black76":
            result = b76_greeks(
                F=params["F"], K=params["K"], T=params["T"],
                r=params["r"], sigma=params["sigma"],
                option_type=option_type, second_order=second_order,
            )
        case "bachelier":
            result = bachelier_greeks(
                F=params["F"], K=params["K"], T=params["T"],
                r=params["r"], sigma_n=params["sigma_n"],
                option_type=option_type,
            )
        case "baw":
            import warnings
            warnings.warn(
                "model='baw' is deprecated. Routing to model='crr'.",
                DeprecationWarning, stacklevel=2,
            )
            from .models.crr import crr_greeks as _crr_g
            result = _crr_g(
                S=params["S"], K=params["K"], T=params["T"],
                r=params["r"], sigma=params["sigma"],
                q=params.get("q", 0.0), option_type=option_type,
                N=params.get("N", 150),
            )
        case "crr":
            from .models.crr import crr_greeks
            result = crr_greeks(
                S=params["S"], K=params["K"], T=params["T"],
                r=params["r"], sigma=params["sigma"],
                q=params.get("q", 0.0), option_type=option_type,
                N=params.get("N", 150),
            )

    result["greeks_check"] = check_greeks_bounds(result, option_type)
    return result


def implied_vol(params: dict) -> dict:
    """Route an implied volatility request to the solver.

    Args:
        params: Dict with keys:
            model: "bs", "black76", or "bachelier"
            S_or_F: Spot or futures price
            K: Strike price
            T: Time to expiry
            r: Risk-free rate
            market_price: Observed option price
            q: Dividend yield (optional, BS only)
            option_type: "call" or "put"

    Returns:
        Dict with iv, converged, method, iterations, error, moneyness.
    """
    model = params.get("model", "bs")
    params = validate_params(params, model, "implied_vol")
    return solve_iv(
        S_or_F=params["S_or_F"],
        K=params["K"],
        T=params["T"],
        r=params["r"],
        market_price=params["market_price"],
        q=params.get("q", 0.0),
        option_type=params["option_type"],
        model=model,
    )


def implied_vol_batch(contracts: list[dict], tol: float = 1e-6) -> list[dict]:
    """Batch IV solver using vectorized Newton-Raphson when possible.

    Uses vectorized solver for homogeneous batches (same model, not Bachelier).
    Falls back to scalar solver for mixed-model or Bachelier batches.

    Args:
        contracts: List of dicts with keys per solve_iv.
        tol: Convergence tolerance.

    Returns:
        List of result dicts in same order as input.
    """
    return solve_iv_batch_vec(contracts, tol=tol)
