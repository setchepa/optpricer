"""Put-call parity analysis split by liquidity tier."""

import pandas as pd
from validation.data_fetcher import MarketSnapshot


def check_parity_by_liquidity(
    snapshot: MarketSnapshot,
    parity_df: pd.DataFrame,
) -> dict:
    """Split PCP results into liquidity tiers and report compliance separately.

    Tiers (applied to BOTH legs):
        liquid_core: 0.92 <= K/S <= 1.08 AND both legs volume > 0
        tradeable:   0.80 <= K/S <= 1.20 AND at least one leg volume > 0
        illiquid:    everything else
    """
    chain = snapshot.chain.copy()
    S = snapshot.spot

    # Build volume lookup
    vol_lookup = {}
    for _, row in chain.iterrows():
        key = (row["expiry"], float(row["strike"]), row["option_type"])
        vol_lookup[key] = float(row.get("volume", 0) or 0)

    parity = parity_df.copy()
    parity["call_vol"] = parity.apply(
        lambda r: vol_lookup.get((r["expiry"], r["strike"], "call"), 0),
        axis=1)
    parity["put_vol"] = parity.apply(
        lambda r: vol_lookup.get((r["expiry"], r["strike"], "put"), 0),
        axis=1)
    parity["moneyness"] = parity["strike"] / S

    def tier(row):
        m = row["moneyness"]
        cv = row["call_vol"]
        pv = row["put_vol"]
        if 0.92 <= m <= 1.08 and cv > 0 and pv > 0:
            return "liquid_core"
        elif 0.80 <= m <= 1.20 and (cv > 0 or pv > 0):
            return "tradeable"
        else:
            return "illiquid"

    parity["tier"] = parity.apply(tier, axis=1)

    results = {}
    for tier_name in ["liquid_core", "tradeable", "illiquid"]:
        sub = parity[parity["tier"] == tier_name]
        if sub.empty:
            results[tier_name] = {"n": 0}
            continue

        within = (~sub["exceeds_spread"]).mean()
        results[tier_name] = {
            "n": len(sub),
            "mean_violation": round(float(sub["violation"].mean()), 5),
            "pct_within_spread": round(float(within), 4),
            "median_spread": round(float(sub["spread_tolerance"].median()), 5),
            "worst": sub.nlargest(3, "violation")[
                ["expiry", "strike", "moneyness",
                 "violation", "spread_tolerance"]
            ].to_dict("records"),
        }

    return results
