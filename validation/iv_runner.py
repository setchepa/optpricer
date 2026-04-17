"""Run the engine's IV solver on a real options chain."""

import pandas as pd
import numpy as np
from engine.iv_solver_vectorized import solve_iv_batch_vec
from validation.data_fetcher import MarketSnapshot


def run_iv_on_chain(snapshot: MarketSnapshot,
                    use_mid: bool = True) -> pd.DataFrame:
    """Compute implied volatility for every contract in the chain.

    Args:
        snapshot: MarketSnapshot from data_fetcher.
        use_mid: Use mid price (True) or last trade (False).

    Returns:
        Chain DataFrame with engine IV results appended.
    """
    chain = snapshot.chain.copy()
    price_col = "mid" if use_mid else "last"

    # Classify moneyness
    chain["moneyness"] = chain["strike"] / snapshot.spot
    chain["classification"] = pd.cut(
        chain["moneyness"],
        bins=[0, 0.85, 0.97, 1.03, 1.15, np.inf],
        labels=["deep_itm", "itm", "atm", "otm", "deep_otm"],
    )

    # Build batch contracts
    contracts = []
    for _, row in chain.iterrows():
        contracts.append({
            "S_or_F": float(row["S"]),
            "K": float(row["strike"]),
            "T": float(row["T"]),
            "r": float(row["r"]),
            "q": float(row["q"]),
            "market_price": float(row[price_col]),
            "option_type": str(row["option_type"]),
            "model": "bs",
        })

    results = solve_iv_batch_vec(contracts)

    chain["price_used"] = chain[price_col]
    chain["engine_iv"] = [r["iv"] if r["iv"] is not None
                          else np.nan for r in results]
    chain["engine_converged"] = [r["converged"] for r in results]
    chain["engine_method"] = [r.get("method") for r in results]
    chain["engine_error"] = [r.get("error") for r in results]
    chain["iv_diff_vs_yf"] = chain["engine_iv"] - chain["implied_vol_yf"]

    return chain


def summarize_iv_results(chain: pd.DataFrame) -> dict:
    """Summarize IV solver results across the chain.

    Returns dict with convergence stats, YF comparison, and breakdowns.
    """
    total = len(chain)
    converged = chain[chain["engine_converged"]]
    failed = chain[~chain["engine_converged"]]

    failure_breakdown = (failed["engine_error"]
                         .value_counts()
                         .to_dict())

    # IV comparison vs Yahoo
    both_available = converged.dropna(subset=["implied_vol_yf", "engine_iv"])
    diff = both_available["iv_diff_vs_yf"].abs()
    iv_vs_yf = {
        "count": len(both_available),
        "mean": round(float(diff.mean()), 5) if len(diff) else None,
        "std": round(float(diff.std()), 5) if len(diff) else None,
        "max": round(float(diff.max()), 5) if len(diff) else None,
        "pct_within_1pt": float((diff < 0.01).mean()) if len(diff) else None,
        "pct_within_3pt": float((diff < 0.03).mean()) if len(diff) else None,
    }

    by_moneyness = (chain.groupby("classification", observed=True)
                    ["engine_converged"].mean()
                    .round(4).to_dict())

    by_expiry = (chain.groupby("expiry")
                 ["engine_converged"].mean()
                 .round(4).to_dict())

    suspicious = both_available[both_available["iv_diff_vs_yf"].abs() > 0.03][
        ["expiry", "option_type", "strike", "moneyness", "price_used",
         "engine_iv", "implied_vol_yf", "iv_diff_vs_yf", "engine_method"]
    ].sort_values("iv_diff_vs_yf", key=abs, ascending=False)

    return {
        "total_contracts": total,
        "converged": len(converged),
        "failed": len(failed),
        "convergence_rate": round(len(converged) / total, 4) if total else 0,
        "newton_count": int((chain["engine_method"] == "newton").sum()),
        "brent_count": int((chain["engine_method"] == "brent").sum()),
        "failure_breakdown": failure_breakdown,
        "iv_vs_yf_stats": iv_vs_yf,
        "by_moneyness": by_moneyness,
        "by_expiry": by_expiry,
        "suspicious": suspicious,
    }
