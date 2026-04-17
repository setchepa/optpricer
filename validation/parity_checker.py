"""Test put-call parity on real market data."""

import pandas as pd
import numpy as np
from validation.data_fetcher import MarketSnapshot


def check_parity_real(snapshot: MarketSnapshot) -> pd.DataFrame:
    """Check PCP for each (expiry, strike) pair with both call and put.

    PCP: C - P = S*exp(-qT) - K*exp(-rT)
    Violations compared to combined half-spread of both legs.

    Returns DataFrame with one row per matched pair.
    """
    chain = snapshot.chain
    S = snapshot.spot
    results = []

    for expiry in chain["expiry"].unique():
        exp_chain = chain[chain["expiry"] == expiry]
        T = float(exp_chain["T"].iloc[0])
        r = float(exp_chain["r"].iloc[0])
        q = float(exp_chain["q"].iloc[0])

        calls = exp_chain[exp_chain["option_type"] == "call"].set_index("strike")
        puts = exp_chain[exp_chain["option_type"] == "put"].set_index("strike")

        common_strikes = calls.index.intersection(puts.index)

        for K in common_strikes:
            c = calls.loc[K]
            p = puts.loc[K]

            # Handle duplicate strikes (multiple rows per strike)
            if isinstance(c, pd.DataFrame):
                c = c.iloc[0]
            if isinstance(p, pd.DataFrame):
                p = p.iloc[0]

            call_mid = float(c["mid"])
            put_mid = float(p["mid"])
            call_bid = float(c["bid"])
            call_ask = float(c["ask"])
            put_bid = float(p["bid"])
            put_ask = float(p["ask"])

            if call_mid <= 0 or put_mid <= 0:
                continue

            pcp_lhs = call_mid - put_mid
            pcp_rhs = S * np.exp(-q * T) - K * np.exp(-r * T)
            violation = abs(pcp_lhs - pcp_rhs)

            call_half_spread = (call_ask - call_bid) / 2
            put_half_spread = (put_ask - put_bid) / 2
            spread_tol = call_half_spread + put_half_spread

            results.append({
                "expiry": expiry,
                "strike": float(K),
                "T": T,
                "call_mid": round(call_mid, 4),
                "put_mid": round(put_mid, 4),
                "pcp_lhs": round(pcp_lhs, 4),
                "pcp_rhs": round(pcp_rhs, 4),
                "violation": round(violation, 4),
                "spread_tolerance": round(spread_tol, 4),
                "exceeds_spread": violation > spread_tol,
                "moneyness": round(float(K) / S, 4),
            })

    return pd.DataFrame(results)


def summarize_parity(parity_df: pd.DataFrame) -> dict:
    """Summarize PCP check results."""
    if parity_df.empty:
        return {"error": "no matched call/put pairs found"}

    return {
        "pairs_checked": len(parity_df),
        "mean_violation": round(float(parity_df["violation"].mean()), 5),
        "max_violation": round(float(parity_df["violation"].max()), 5),
        "pct_within_spread": round(
            float((~parity_df["exceeds_spread"]).mean()), 4),
        "arbitrage_flags": int(parity_df["exceeds_spread"].sum()),
        "by_expiry": (parity_df.groupby("expiry")["violation"]
                      .mean().round(5).to_dict()),
        "worst_violations": parity_df.nlargest(5, "violation")[
            ["expiry", "strike", "moneyness",
             "violation", "spread_tolerance", "exceeds_spread"]
        ].to_dict("records"),
    }
