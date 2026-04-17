"""Analyze the shape of the computed volatility surface."""

import pandas as pd
import numpy as np


def analyze_vol_surface(chain: pd.DataFrame) -> dict:
    """Analyze IV surface shape for structural properties.

    Checks:
        1. Vol skew: OTM put IV > ATM IV (equity skew)
        2. Term structure: ATM total variance increases with T
        3. Calendar spread: no-arb sigma^2*T non-decreasing
        4. Butterfly: convexity in strike (second derivative >= 0)

    Returns dict with findings for each check.
    """
    converged = chain[chain["engine_converged"]].copy()

    # 1. Skew analysis
    skew_by_expiry = {}
    for expiry, group in converged.groupby("expiry"):
        calls = group[group["option_type"] == "call"]
        puts = group[group["option_type"] == "put"]

        otm_calls = calls[calls["moneyness"] > 1.02]["engine_iv"].median()
        atm_calls = calls[(calls["moneyness"] >= 0.98) &
                          (calls["moneyness"] <= 1.02)]["engine_iv"].median()
        otm_puts = puts[puts["moneyness"] < 0.98]["engine_iv"].median()

        skew_by_expiry[expiry] = {
            "atm_iv": round(float(atm_calls), 4)
                      if not pd.isna(atm_calls) else None,
            "otm_call_iv": round(float(otm_calls), 4)
                           if not pd.isna(otm_calls) else None,
            "otm_put_iv": round(float(otm_puts), 4)
                          if not pd.isna(otm_puts) else None,
            "put_skew": round(float(otm_puts - atm_calls), 4)
                        if not pd.isna(otm_puts) and not pd.isna(atm_calls)
                        else None,
            "skew_direction": "normal (puts > calls)" if (
                not pd.isna(otm_puts) and
                not pd.isna(atm_calls) and
                otm_puts > atm_calls
            ) else "inverted or unavailable",
        }

    # 2. ATM term structure
    atm_by_expiry = {}
    for expiry, group in converged.groupby("expiry"):
        atm = group[(group["moneyness"] >= 0.98) &
                    (group["moneyness"] <= 1.02)]
        if not atm.empty:
            T = float(atm["T"].iloc[0])
            iv = float(atm["engine_iv"].median())
            vol2 = round(iv**2 * T, 6)
            atm_by_expiry[expiry] = {"T": T, "atm_iv": round(iv, 4),
                                     "total_variance": vol2}

    ts_items = sorted(atm_by_expiry.items(),
                      key=lambda x: x[1]["T"])
    calendar_violations = []
    for i in range(len(ts_items) - 1):
        e1, d1 = ts_items[i]
        e2, d2 = ts_items[i + 1]
        if d2["total_variance"] < d1["total_variance"] - 1e-6:
            calendar_violations.append({
                "expiry_1": e1, "var_1": d1["total_variance"],
                "expiry_2": e2, "var_2": d2["total_variance"],
                "violation": round(
                    d1["total_variance"] - d2["total_variance"], 6),
            })

    # 3. Butterfly convexity
    butterfly_violations = []
    for expiry, group in converged.groupby("expiry"):
        calls = (group[group["option_type"] == "call"]
                 .sort_values("strike")
                 .dropna(subset=["engine_iv"]))
        strikes = calls["strike"].values
        ivs = calls["engine_iv"].values

        if len(strikes) < 3:
            continue

        for i in range(1, len(strikes) - 1):
            K1, K2, K3 = strikes[i - 1], strikes[i], strikes[i + 1]
            v1, v2, v3 = ivs[i - 1], ivs[i], ivs[i + 1]
            second_diff = (v3 - 2 * v2 + v1)
            if second_diff < -0.02:
                butterfly_violations.append({
                    "expiry": expiry,
                    "K1": K1, "K2": K2, "K3": K3,
                    "v1": round(v1, 4), "v2": round(v2, 4),
                    "v3": round(v3, 4),
                    "second_diff": round(second_diff, 4),
                })

    return {
        "skew_by_expiry": skew_by_expiry,
        "atm_term_structure": {k: v for k, v in ts_items},
        "calendar_violations": calendar_violations,
        "n_calendar_violations": len(calendar_violations),
        "butterfly_violations": butterfly_violations[:10],
        "n_butterfly_violations": len(butterfly_violations),
    }
