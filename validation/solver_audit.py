"""Newton convergence quality audit on real data."""

import numpy as np
import pandas as pd
from engine.models.black_scholes import bs_price
from validation.data_fetcher import MarketSnapshot


def audit_newton_quality(iv_chain: pd.DataFrame,
                         snapshot: MarketSnapshot) -> dict:
    """Recompute price from recovered IV and compare to market price.

    Verifies that 'converged' means the residual is truly small.

    Returns dict with residual statistics and worst contracts.
    """
    chain = iv_chain[iv_chain["engine_converged"]].copy()
    residuals = []
    worst = []

    for _, row in chain.iterrows():
        iv = row.get("engine_iv")
        if iv is None or np.isnan(iv):
            continue

        try:
            repriced = bs_price(
                S=float(row["S"]),
                K=float(row["strike"]),
                T=float(row["T"]),
                r=float(row["r"]),
                sigma=float(iv),
                q=float(row["q"]),
                option_type=str(row["option_type"]),
            )
            mp = float(row["price_used"])
            res = abs(repriced - mp)
            rel = res / mp if mp > 1e-8 else res
            residuals.append(res)
            worst.append({
                "expiry": row["expiry"],
                "option_type": row["option_type"],
                "strike": row["strike"],
                "moneyness": row["moneyness"],
                "market_price": round(mp, 5),
                "repriced": round(repriced, 5),
                "residual": round(res, 8),
                "relative": round(rel, 6),
                "engine_iv": round(iv, 6),
            })
        except Exception:
            residuals.append(float("nan"))

    if not residuals:
        return {"error": "no converged contracts to audit"}

    res_arr = np.array([r for r in residuals if not np.isnan(r)])
    worst_sorted = sorted(worst, key=lambda x: x["residual"], reverse=True)

    return {
        "contracts_audited": len(res_arr),
        "max_residual": round(float(res_arr.max()), 8),
        "mean_residual": round(float(res_arr.mean()), 8),
        "pct_below_1e4": round(float((res_arr < 1e-4).mean()), 4),
        "pct_below_1e6": round(float((res_arr < 1e-6).mean()), 4),
        "any_above_1pct_rel": any(w["relative"] > 0.01 for w in worst),
        "worst_10": worst_sorted[:10],
        "brent_was_needed": int((iv_chain["engine_method"] == "brent").sum()),
        "newton_only": int((iv_chain["engine_method"] == "newton").sum()),
    }
