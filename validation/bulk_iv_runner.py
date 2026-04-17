"""Bulk IV extraction across all fetched contracts."""

import pandas as pd
import numpy as np
from engine.iv_solver_vectorized import solve_iv_batch_vec
from engine.iv_solver import solve_iv_batch

KNOWN_ERRORS = [
    "price_indistinguishable_from_intrinsic",
    "price_below_intrinsic",
    "non_positive_or_nan_price",
    "no_solution_in_bounds",
]

FAILURE_INTERPRETATIONS = {
    "price_indistinguishable": "near-expiry/deep-OTM with zero time value — correct engine behavior",
    "price_below_intrinsic": "stale or crossed market quotes — data quality issue",
    "non_positive_or_nan_pr": "zero-bid contracts with no mid-price — expected on illiquid strikes",
    "no_solution_in_bounds": "INVESTIGATE if on liquid ATM contracts — may indicate model gap",
}


def run_iv_bulk(all_contracts, use_mid=True, liquid_only=False):
    """Extract IV for every contract. Returns augmented DataFrame."""
    chain = all_contracts.copy()
    price_col = "mid" if use_mid else "last"

    if liquid_only:
        mask = ((chain["volume"].fillna(0) > 0) &
                chain["moneyness"].between(0.80, 1.20))
        chain = chain[mask].copy()
        print(f"  Liquid filter: {len(chain)} contracts")

    contracts = [{
        "S_or_F": float(row["S"]), "K": float(row["strike"]),
        "T": float(row["T"]), "r": float(row["r"]),
        "q": float(row["q"]), "market_price": float(row[price_col]),
        "option_type": str(row["option_type"]), "model": "bs",
    } for _, row in chain.iterrows()]

    print(f"  Solving IV for {len(contracts)} contracts...")
    results = solve_iv_batch_vec(contracts)

    chain["engine_iv"] = [r.get("iv") for r in results]
    chain["engine_converged"] = [r.get("converged", False) for r in results]
    chain["engine_method"] = [r.get("method") for r in results]
    chain["engine_error"] = [r.get("error") for r in results]
    chain["price_used"] = chain[price_col]
    chain["iv_diff_vs_yf"] = (chain["engine_iv"].astype(float) -
                               chain["implied_vol_yf"].astype(float))
    return chain


def iv_summary_by_ticker(iv_chain):
    """Per-ticker IV convergence and quality summary with failure breakdown."""
    rows = []
    for symbol, group in iv_chain.groupby("symbol"):
        n = len(group)
        conv = group[group["engine_converged"]]
        both = conv.dropna(subset=["implied_vol_yf", "engine_iv"])
        diff = both["iv_diff_vs_yf"].abs() if len(both) else pd.Series([])
        fails = group[~group["engine_converged"]]
        meta = group.iloc[0]

        # Structured failure counts
        fail_counts = {}
        for err in KNOWN_ERRORS:
            key = f"fail_{err[:20]}"
            fail_counts[key] = int(
                fails["engine_error"].str.contains(err, na=False).sum()
            )
        known_total = sum(
            fails["engine_error"].str.contains(e, na=False).sum()
            for e in KNOWN_ERRORS
        )
        fail_counts["fail_other"] = int(len(fails) - known_total)

        dominant = (fails["engine_error"].value_counts().index[0]
                    if len(fails) > 0 else "")

        rows.append({
            "symbol": symbol,
            "asset_class": meta.get("asset_class", ""),
            "sector": meta.get("sector", ""),
            "n_contracts": n,
            "n_converged": len(conv),
            "convergence_rate": round(len(conv) / n, 4) if n else 0,
            "pct_newton": round(float((group["engine_method"] == "newton").mean()), 4),
            "mean_iv": round(float(conv["engine_iv"].mean()), 4) if len(conv) else None,
            "std_iv": round(float(conv["engine_iv"].std()), 4) if len(conv) else None,
            "mean_iv_diff_vs_yf": round(float(diff.mean()), 5) if len(diff) else None,
            "pct_within_3pt": round(float((diff < 0.03).mean()), 4) if len(diff) else None,
            **fail_counts,
            "dominant_failure": dominant,
        })
    return pd.DataFrame(rows).sort_values("convergence_rate", ascending=False)
