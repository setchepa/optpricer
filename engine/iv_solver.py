"""Implied volatility solver using Newton-Raphson with Brent's method fallback.

Stage 1: Newton-Raphson — fast convergence (3-5 iterations near ATM).
Stage 2: Brent's method — robust fallback for deep OTM/ITM and near-expiry.
"""

import math

import numpy as np
from scipy.optimize import brentq

from .utils import check_finite
from .models.black_scholes import bs_price, bs_greeks
from .models.black76 import b76_price, b76_greeks
from .models.bachelier import bachelier_price, bachelier_greeks


def _get_pricing_fn(model: str):
    """Return (price_fn, vega_fn_or_greeks_fn) for the given model."""
    if model == "bs":
        return bs_price, bs_greeks
    elif model == "black76":
        return b76_price, b76_greeks
    elif model == "bachelier":
        return bachelier_price, bachelier_greeks
    else:
        raise ValueError(f"Unknown model '{model}'. Use 'bs', 'black76', or 'bachelier'.")


def _compute_intrinsic(S_or_F: float, K: float, T: float, r: float,
                       q: float, option_type: str, model: str) -> float:
    """Compute intrinsic value based on model type."""
    if model == "bs":
        discount_S = S_or_F * np.exp(-q * T)
        discount_K = K * np.exp(-r * T)
    else:
        exp_rT = np.exp(-r * T)
        discount_S = S_or_F * exp_rT
        discount_K = K * exp_rT

    if option_type == "call":
        return max(0.0, discount_S - discount_K)
    else:
        return max(0.0, discount_K - discount_S)


def solve_iv_baw(S_or_F: float, K: float, T: float, r: float,
                 market_price: float, q: float = 0.0,
                 option_type: str = "call",
                 tol: float = 1e-6, max_iter: int = 100) -> dict:
    """IV solver for American options using BAW as pricing objective.

    .. deprecated:: Use model='crr' for reliable American IV extraction.
    """
    import warnings
    warnings.warn(
        "BAW IV solver is deprecated. Use model='crr' instead.",
        DeprecationWarning, stacklevel=2,
    )
    from .models.baw import baw_price

    for pname, pval in [("S_or_F", S_or_F), ("K", K), ("T", T),
                         ("r", r), ("q", q)]:
        check_finite(pval, pname)

    moneyness = round(S_or_F / K, 6) if K != 0 else None
    fail = {"iv": None, "converged": False, "method": None,
            "iterations": None, "moneyness": moneyness,
            "error": None, "model": "baw_american",
            "european_iv": None, "early_exercise_premium": None}

    if not math.isfinite(market_price) or market_price <= 0:
        fail["error"] = "non_positive_or_nan_price"
        return fail

    intrinsic = max(0.0, (S_or_F - K) if option_type == "call" else (K - S_or_F))
    if market_price < intrinsic - tol:
        fail["error"] = "price_below_intrinsic"
        return fail
    if abs(market_price - intrinsic) < 1e-10:
        fail["error"] = "price_indistinguishable_from_intrinsic"
        return fail

    def objective(sigma):
        return baw_price(S=S_or_F, K=K, T=T, r=r, sigma=sigma,
                         q=q, option_type=option_type) - market_price

    def baw_vega(sigma):
        h = max(sigma * 0.001, 1e-5)
        return (baw_price(S=S_or_F, K=K, T=T, r=r, sigma=sigma + h,
                          q=q, option_type=option_type) -
                baw_price(S=S_or_F, K=K, T=T, r=r, sigma=sigma - h,
                          q=q, option_type=option_type)) / (2 * h)

    # Initial guess
    F_approx = S_or_F * np.exp((r - q) * T)
    log_m = abs(np.log(F_approx / K)) if K > 0 else 0.0
    if log_m < 1e-10:
        sigma = market_price / (S_or_F * np.sqrt(T / (2 * np.pi)))
    else:
        sigma = np.sqrt(2 * log_m / max(T, 1e-10))
    sigma = float(np.clip(sigma, 1e-4, 10.0))

    # Newton-Raphson
    for i in range(max_iter):
        try:
            diff = objective(sigma)
            vega = baw_vega(sigma)
        except Exception:
            break
        if abs(diff) < tol:
            euro_iv = _get_euro_iv(S_or_F, K, T, r, market_price, q,
                                   option_type)
            eep = _get_eep(S_or_F, K, T, r, sigma, q, option_type)
            return {"iv": round(sigma, 8), "converged": True,
                    "method": "newton", "iterations": i + 1,
                    "error": None, "moneyness": moneyness,
                    "model": "baw_american",
                    "european_iv": euro_iv, "early_exercise_premium": eep}
        if abs(vega) < 1e-10:
            break
        sigma = float(np.clip(sigma - diff / vega, 1e-4, 10.0))

    # Brent fallback
    try:
        sigma_b = brentq(objective, 1e-4, 10.0, xtol=tol, maxiter=500)
        euro_iv = _get_euro_iv(S_or_F, K, T, r, market_price, q,
                               option_type)
        return {"iv": round(sigma_b, 8), "converged": True,
                "method": "brent", "iterations": None,
                "error": None, "moneyness": moneyness,
                "model": "baw_american",
                "european_iv": euro_iv, "early_exercise_premium": None}
    except ValueError:
        fail["error"] = "no_solution_in_bounds"
        return fail


def _get_euro_iv(S, K, T, r, mp, q, ot):
    """Get European IV for comparison (helper)."""
    try:
        r2 = solve_iv(S_or_F=S, K=K, T=T, r=r, market_price=mp,
                      q=q, option_type=ot, model="bs")
        return r2.get("iv")
    except Exception:
        return None


def _get_eep(S, K, T, r, sigma, q, ot):
    """Get early exercise premium at given sigma (helper)."""
    try:
        from .models.baw import baw_price
        baw_p = baw_price(S=S, K=K, T=T, r=r, sigma=sigma,
                          q=q, option_type=ot)
        bs_p = bs_price(S=S, K=K, T=T, r=r, sigma=sigma,
                        q=q, option_type=ot)
        return round(max(0.0, baw_p - bs_p), 6)
    except Exception:
        return None


def solve_iv_crr(S_or_F: float, K: float, T: float, r: float,
                 market_price: float, q: float = 0.0,
                 option_type: str = "call", N: int = 150,
                 tol: float = 1e-6, max_iter: int = 100) -> dict:
    """IV solver for American options using CRR binomial tree.

    Monotone pricing function — reliable for both calls and puts.
    """
    from .models.crr import crr_price

    for pname, pval in [("S_or_F", S_or_F), ("K", K), ("T", T),
                         ("r", r), ("q", q)]:
        check_finite(pval, pname)

    moneyness = round(S_or_F / K, 6) if K != 0 else None
    fail = {"iv": None, "converged": False, "method": None,
            "iterations": None, "moneyness": moneyness,
            "error": None, "model": "crr_american", "N": N,
            "european_iv": None, "early_exercise_premium": None}

    if not math.isfinite(market_price) or market_price <= 0:
        fail["error"] = "non_positive_or_nan_price"
        return fail

    intrinsic = max(0.0, (S_or_F - K) if option_type == "call" else (K - S_or_F))
    if market_price < intrinsic - tol:
        fail["error"] = "price_below_intrinsic"
        return fail
    if abs(market_price - intrinsic) < 1e-10:
        fail["error"] = "price_indistinguishable_from_intrinsic"
        return fail

    def objective(sigma):
        return crr_price(S=S_or_F, K=K, T=T, r=r, sigma=sigma,
                         q=q, option_type=option_type, N=N) - market_price

    def crr_vega(sigma):
        h = max(sigma * 0.001, 1e-5)
        return (crr_price(S=S_or_F, K=K, T=T, r=r, sigma=sigma + h,
                          q=q, option_type=option_type, N=N) -
                crr_price(S=S_or_F, K=K, T=T, r=r, sigma=sigma - h,
                          q=q, option_type=option_type, N=N)) / (2 * h)

    # Initial guess
    F_approx = S_or_F * np.exp((r - q) * T)
    log_m = abs(np.log(F_approx / K)) if K > 0 else 0.0
    if log_m < 1e-10:
        sigma = market_price / (S_or_F * np.sqrt(T / (2 * np.pi)))
    else:
        sigma = np.sqrt(2 * log_m / max(T, 1e-10))
    sigma = float(np.clip(sigma, 1e-4, 10.0))

    # Newton-Raphson
    for i in range(max_iter):
        try:
            diff = objective(sigma)
            vega = crr_vega(sigma)
        except Exception:
            break
        if abs(diff) < tol:
            euro_iv = _get_euro_iv(S_or_F, K, T, r, market_price, q,
                                   option_type)
            eep = None
            try:
                crr_p = crr_price(S_or_F, K, T, r, sigma, q, option_type, N)
                bs_p = bs_price(S_or_F, K, T, r, sigma, q, option_type)
                eep = round(max(0.0, crr_p - bs_p), 6)
            except Exception:
                pass
            return {"iv": round(sigma, 8), "converged": True,
                    "method": "newton", "iterations": i + 1,
                    "error": None, "moneyness": moneyness,
                    "model": "crr_american", "N": N,
                    "european_iv": euro_iv, "early_exercise_premium": eep}
        if abs(vega) < 1e-10:
            break
        sigma = float(np.clip(sigma - diff / vega, 1e-4, 10.0))

    # Brent fallback
    try:
        sigma_b = brentq(objective, 1e-4, 10.0, xtol=tol, maxiter=500)
        euro_iv = _get_euro_iv(S_or_F, K, T, r, market_price, q,
                               option_type)
        return {"iv": round(sigma_b, 8), "converged": True,
                "method": "brent", "iterations": None,
                "error": None, "moneyness": moneyness,
                "model": "crr_american", "N": N,
                "european_iv": euro_iv, "early_exercise_premium": None}
    except ValueError:
        fail["error"] = "no_solution_in_bounds"
        return fail


def solve_iv(S_or_F: float, K: float, T: float, r: float,
             market_price: float, q: float = 0.0,
             option_type: str = "call", model: str = "bs",
             tol: float = 1e-6, max_iter: int = 100) -> dict:
    """Solve for implied volatility using Newton-Raphson with Brent fallback.

    Args:
        S_or_F: Spot price (BS/BAW) or futures price (B76/Bachelier).
        K: Strike price.
        T: Time to expiry in years.
        r: Risk-free rate (decimal).
        market_price: Observed market price of the option.
        q: Continuous dividend yield (BS/BAW only).
        option_type: "call" or "put".
        model: "bs", "black76", "bachelier", "baw", or "crr".
        tol: Convergence tolerance.
        max_iter: Maximum Newton-Raphson iterations.

    Returns:
        Dict with keys: iv, converged, method, iterations, error, moneyness.
    """
    # Route American models to dedicated solvers
    if model == "baw":
        return solve_iv_baw(S_or_F=S_or_F, K=K, T=T, r=r,
                            market_price=market_price, q=q,
                            option_type=option_type, tol=tol,
                            max_iter=max_iter)
    if model == "crr":
        return solve_iv_crr(S_or_F=S_or_F, K=K, T=T, r=r,
                            market_price=market_price, q=q,
                            option_type=option_type, tol=tol,
                            max_iter=max_iter)

    # Validate structural parameters (NaN/inf = programming error → raise)
    for pname, pval in [("S_or_F", S_or_F), ("K", K), ("T", T),
                         ("r", r), ("q", q)]:
        check_finite(pval, pname)

    moneyness = S_or_F / K if K != 0 else float('inf')

    base_result = {
        "iv": None,
        "converged": False,
        "method": None,
        "iterations": None,
        "error": None,
        "moneyness": round(moneyness, 8),
    }

    # Pre-flight checks
    # NaN/inf market_price is bad market data → return error dict, don't raise
    if not math.isfinite(market_price) or market_price <= 0:
        base_result["error"] = "non_positive_price"
        return base_result

    intrinsic = _compute_intrinsic(S_or_F, K, T, r, q, option_type, model)
    if market_price < intrinsic - tol:
        base_result["error"] = "price_below_intrinsic"
        return base_result

    # Check if time value is indistinguishable from zero
    time_value = market_price - intrinsic
    if abs(time_value) < 1e-10:
        base_result["error"] = (
            "price_indistinguishable_from_intrinsic — "
            "time value is zero to machine precision; IV is undefined"
        )
        base_result["moneyness"] = round(S_or_F / K, 6) if K != 0 else None
        return base_result

    price_fn, greeks_fn = _get_pricing_fn(model)

    def _price_at_sigma(sigma):
        if model == "bs":
            return price_fn(S_or_F, K, T, r, sigma, q, option_type)
        else:
            return price_fn(S_or_F, K, T, r, sigma, option_type)

    def _vega_at_sigma(sigma):
        if model == "bs":
            g = greeks_fn(S_or_F, K, T, r, sigma, q, option_type)
        else:
            g = greeks_fn(S_or_F, K, T, r, sigma, option_type)
        # Vega in greeks is per 1 vol point (divided by 100), so multiply back
        return g["vega"] * 100.0

    # Model-aware bounds and initial guess
    if model == "bachelier":
        # Normal vol initial guess: sigma_n ≈ price / (sqrt(T/(2π)) * exp(-r*T))
        sigma = market_price / (np.sqrt(T / (2 * np.pi)) * np.exp(-r * T))
        ref = abs(S_or_F) if S_or_F != 0 else 1.0
        sigma = max(1e-4, min(sigma, 100.0 * ref))
        sigma_upper = 100.0 * ref
    else:
        # Brenner-Subrahmanyam approximation — robust across the full vol range
        F_approx = S_or_F * np.exp((r - q) * T)
        log_moneyness = abs(np.log(F_approx / K)) if K > 0 else 0.0
        if log_moneyness < 1e-10:
            # ATM: sigma ≈ price / (S * sqrt(T / (2π)))
            sigma = market_price / (S_or_F * np.sqrt(T / (2 * np.pi)))
            sigma = max(1e-4, min(sigma, 10.0))
        else:
            # Away from ATM: BS88 approximation
            sigma = np.sqrt(2 * log_moneyness / T)
            sigma = max(1e-4, min(sigma, 10.0))
        sigma_upper = 10.0

    # Stage 1: Newton-Raphson
    for i in range(max_iter):
        try:
            p = _price_at_sigma(sigma)
        except (ValueError, ZeroDivisionError):
            break

        diff = p - market_price
        if abs(diff) < tol:
            base_result["iv"] = round(sigma, 8)
            base_result["converged"] = True
            base_result["method"] = "newton"
            base_result["iterations"] = i + 1
            return base_result

        vega = _vega_at_sigma(sigma)
        if abs(vega) < 1e-10:
            break

        sigma = sigma - diff / vega
        sigma = max(1e-4, min(sigma, sigma_upper))

    # Stage 2: Brent's method
    def objective(sigma):
        return _price_at_sigma(sigma) - market_price

    try:
        iv = brentq(objective, 1e-4, sigma_upper, xtol=tol)
        base_result["iv"] = round(iv, 8)
        base_result["converged"] = True
        base_result["method"] = "brent"
        base_result["iterations"] = None
        return base_result
    except ValueError:
        base_result["error"] = "no_solution_in_bounds"
        return base_result


def solve_iv_batch(contracts: list[dict], tol: float = 1e-6) -> list[dict]:
    """Solve implied volatility for a batch of contracts.

    Args:
        contracts: List of dicts, each with keys: S_or_F, K, T, r,
            market_price, q (optional), option_type, model.
        tol: Convergence tolerance.

    Returns:
        List of solve_iv result dicts in the same order.
    """
    results = []
    for contract in contracts:
        try:
            result = solve_iv(
                S_or_F=contract["S_or_F"],
                K=contract["K"],
                T=contract["T"],
                r=contract["r"],
                market_price=contract["market_price"],
                q=contract.get("q", 0.0),
                option_type=contract["option_type"],
                model=contract["model"],
                tol=tol,
            )
        except Exception as e:
            result = {
                "iv": None,
                "converged": False,
                "method": None,
                "iterations": None,
                "error": str(e),
                "moneyness": None,
            }
        results.append(result)
    return results
