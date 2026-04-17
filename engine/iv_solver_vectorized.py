"""Vectorized Newton-Raphson IV solver for homogeneous batches.

Eliminates per-contract scipy overhead by computing d1, d2, N(d1), n(d1)
for all contracts simultaneously via numpy arrays.
"""

import numpy as np
from scipy.stats import norm

from .iv_solver import solve_iv, solve_iv_batch


def solve_iv_batch_vec(contracts: list[dict], tol: float = 1e-6,
                       max_iter: int = 100) -> list[dict]:
    """Vectorized Newton-Raphson IV solver for homogeneous batches.

    Contracts must all use the same model ("bs" or "black76") for
    vectorization to apply. Mixed-model batches and Bachelier contracts
    route to the scalar solver.

    Args:
        contracts: List of dicts with keys: S_or_F, K, T, r, market_price,
            q (optional), option_type, model.
        tol: Convergence tolerance.
        max_iter: Maximum Newton-Raphson iterations.

    Returns:
        List of dicts in same order as input — identical schema to
        solve_iv_batch.
    """
    if not contracts:
        return []

    # Group by model
    models = {c.get("model", "bs") for c in contracts}

    # Mixed models or Bachelier → fall back to scalar
    if len(models) > 1 or "bachelier" in models:
        return solve_iv_batch(contracts, tol=tol)

    model = models.pop()

    # Pre-flight: separate valid from invalid contracts
    n_contracts = len(contracts)
    results = [None] * n_contracts
    valid_idx = []

    for i, c in enumerate(contracts):
        mp = c.get("market_price", 0)
        if not np.isfinite(mp) or mp <= 0:
            results[i] = {
                "iv": None, "converged": False, "method": None,
                "iterations": None, "error": "non_positive_price",
                "moneyness": None,
            }
        else:
            valid_idx.append(i)

    if not valid_idx:
        return results

    # Extract arrays for valid contracts
    vc = [contracts[i] for i in valid_idx]
    n_valid = len(vc)

    S = np.array([c.get("S_or_F", c.get("S", 100)) for c in vc], dtype=np.float64)
    K = np.array([c["K"] for c in vc], dtype=np.float64)
    T = np.array([c["T"] for c in vc], dtype=np.float64)
    r = np.array([c["r"] for c in vc], dtype=np.float64)
    q = np.array([c.get("q", 0.0) for c in vc], dtype=np.float64)
    mp = np.array([c["market_price"] for c in vc], dtype=np.float64)
    types = np.array([c.get("option_type", "call") for c in vc])
    is_call = (types == "call")

    # Vectorized intrinsic check
    if model == "bs":
        fwd_S = S * np.exp(-q * T)
        pv_K = K * np.exp(-r * T)
    else:
        fwd_S = S * np.exp(-r * T)
        pv_K = K * np.exp(-r * T)

    intrinsic = np.where(is_call,
                         np.maximum(0.0, fwd_S - pv_K),
                         np.maximum(0.0, pv_K - fwd_S))

    below_intrinsic = mp < intrinsic - tol

    # Zero time value check
    time_val = mp - intrinsic
    zero_tv = np.abs(time_val) < 1e-10

    # Mark below-intrinsic and zero-time-value as invalid
    for local_i, gi in enumerate(valid_idx):
        if below_intrinsic[local_i]:
            results[gi] = {
                "iv": None, "converged": False, "method": None,
                "iterations": None, "error": "price_below_intrinsic",
                "moneyness": round(float(S[local_i] / K[local_i]), 6),
            }
        elif zero_tv[local_i]:
            results[gi] = {
                "iv": None, "converged": False, "method": None,
                "iterations": None,
                "error": ("price_indistinguishable_from_intrinsic — "
                          "time value is zero to machine precision; "
                          "IV is undefined"),
                "moneyness": round(float(S[local_i] / K[local_i]), 6),
            }

    active = ~below_intrinsic & ~zero_tv
    if not np.any(active):
        return results

    # Brenner-Subrahmanyam vectorized initial guess
    F_approx = S * np.exp((r - q) * T)
    log_m = np.abs(np.log(np.where(K > 0, F_approx / K, 1.0)))
    atm_mask = log_m < 1e-10
    sigma = np.where(
        atm_mask,
        mp / (S * np.sqrt(T / (2 * np.pi))),
        np.sqrt(2 * log_m / np.where(T > 0, T, 1e-10))
    )
    sigma = np.clip(sigma, 1e-4, 10.0)

    sqrt_T = np.sqrt(T)
    exp_qT = np.exp(-q * T)
    exp_rT = np.exp(-r * T)

    converged = np.zeros(n_valid, dtype=bool)
    iterations = np.zeros(n_valid, dtype=int)

    # Vectorized Newton-Raphson
    for it in range(max_iter):
        working = active & ~converged
        if not np.any(working):
            break

        if model == "bs":
            d1 = (np.log(S / K) + (r - q + 0.5 * sigma**2) * T) / (sigma * sqrt_T)
        else:
            d1 = (np.log(S / K) + 0.5 * sigma**2 * T) / (sigma * sqrt_T)
        d2 = d1 - sigma * sqrt_T

        if model == "bs":
            price_vec = np.where(
                is_call,
                S * exp_qT * norm.cdf(d1) - K * exp_rT * norm.cdf(d2),
                K * exp_rT * norm.cdf(-d2) - S * exp_qT * norm.cdf(-d1))
            vega_vec = S * exp_qT * norm.pdf(d1) * sqrt_T
        else:
            price_vec = exp_rT * np.where(
                is_call,
                S * norm.cdf(d1) - K * norm.cdf(d2),
                K * norm.cdf(-d2) - S * norm.cdf(-d1))
            vega_vec = S * exp_rT * norm.pdf(d1) * sqrt_T

        diff = price_vec - mp
        close = np.abs(diff) < tol
        newly_converged = working & close
        converged |= newly_converged
        iterations[newly_converged] = it + 1

        # Update sigma where still working and vega is healthy
        vega_ok = np.abs(vega_vec) > 1e-10
        update_mask = working & ~close & vega_ok
        sigma = np.where(update_mask,
                         np.clip(sigma - diff / vega_vec, 1e-4, 10.0),
                         sigma)

        # Mark vega-collapsed contracts for Brent fallback
        # (they'll be handled in the scalar fallback below)

    # Assemble results and fall back to scalar for non-converged
    for local_i, gi in enumerate(valid_idx):
        if results[gi] is not None:
            continue  # already marked invalid
        if converged[local_i]:
            results[gi] = {
                "iv": round(float(sigma[local_i]), 8),
                "converged": True,
                "method": "newton",
                "iterations": int(iterations[local_i]),
                "error": None,
                "moneyness": round(float(S[local_i] / K[local_i]), 6),
            }
        else:
            # Fall back to scalar solve_iv for Brent
            results[gi] = solve_iv(
                S_or_F=float(S[local_i]),
                K=float(K[local_i]),
                T=float(T[local_i]),
                r=float(r[local_i]),
                market_price=float(mp[local_i]),
                q=float(q[local_i]),
                option_type=str(types[local_i]),
                model=model,
                tol=tol,
            )

    return results
