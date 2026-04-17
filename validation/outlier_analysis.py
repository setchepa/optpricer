"""Pattern analysis of IV outliers (engine vs Yahoo disagreements)."""

import pandas as pd
import numpy as np


def analyze_outliers(iv_chain: pd.DataFrame) -> dict:
    """Investigate contracts where engine IV disagrees with Yahoo by >3 pts.

    Determines whether the pattern indicates:
        A. Data quality (zero volume, wide spreads)
        B. Moneyness (concentrated in deep OTM/ITM — expected)
        C. Expiry concentration (data issue on one date)
        D. Option type asymmetry (model issue)
        E. Engine error
    """
    converged = iv_chain[
        iv_chain["engine_converged"] &
        iv_chain["implied_vol_yf"].notna()
    ].copy()

    converged["abs_diff"] = converged["iv_diff_vs_yf"].abs()
    outliers = converged[converged["abs_diff"] > 0.03].copy()
    normal = converged[converged["abs_diff"] <= 0.03].copy()

    if outliers.empty:
        return {"n_outliers": 0, "conclusion": "no outliers"}

    # Pattern A: data quality
    has_volume = "volume" in outliers.columns
    outlier_vol_zero = float((outliers["volume"].fillna(0) == 0).mean()) \
        if has_volume else None
    normal_vol_zero = float((normal["volume"].fillna(0) == 0).mean()) \
        if has_volume and len(normal) else None

    # Pattern B: moneyness distribution
    deep_otm_or_itm = float((
        (outliers["moneyness"] < 0.88) |
        (outliers["moneyness"] > 1.12)
    ).mean())

    # Pattern C: expiry concentration
    outlier_by_expiry = {}
    for exp in converged["expiry"].unique():
        total_in_exp = len(converged[converged["expiry"] == exp])
        outlier_in_exp = len(outliers[outliers["expiry"] == exp])
        if total_in_exp > 0:
            outlier_by_expiry[exp] = round(outlier_in_exp / total_in_exp, 4)

    # Pattern D: option type asymmetry
    outlier_by_type = {}
    for ot in ["call", "put"]:
        total_of_type = len(converged[converged["option_type"] == ot])
        outlier_of_type = len(outliers[outliers["option_type"] == ot])
        if total_of_type > 0:
            outlier_by_type[ot] = round(outlier_of_type / total_of_type, 4)

    primarily_deep_otm_itm = deep_otm_or_itm > 0.75
    type_asymmetry = abs(
        outlier_by_type.get("call", 0) -
        outlier_by_type.get("put", 0)
    ) > 0.15

    if primarily_deep_otm_itm:
        root_cause = ("expected — concentrated in deep OTM/ITM "
                      "(moneyness driven)")
    elif type_asymmetry:
        root_cause = ("INVESTIGATE — call/put asymmetry suggests "
                      "model issue")
    elif any(v > 0.30 for v in outlier_by_expiry.values()):
        max_exp = max(outlier_by_expiry, key=outlier_by_expiry.get)
        root_cause = f"INVESTIGATE — concentrated in expiry {max_exp}"
    else:
        root_cause = "mixed — likely data quality on illiquid strikes"

    sample_cols = ["expiry", "option_type", "strike", "moneyness",
                   "price_used", "engine_iv", "implied_vol_yf",
                   "iv_diff_vs_yf"]
    if has_volume:
        sample_cols.append("volume")

    return {
        "n_outliers": len(outliers),
        "outlier_rate": round(len(outliers) / len(converged), 4),
        "deep_otm_itm_fraction": round(deep_otm_or_itm, 4),
        "outlier_vol_zero_pct": outlier_vol_zero,
        "normal_vol_zero_pct": normal_vol_zero,
        "outlier_by_expiry": outlier_by_expiry,
        "outlier_by_type": outlier_by_type,
        "type_asymmetry_flag": type_asymmetry,
        "root_cause": root_cause,
        "sample_worst": outliers.nlargest(5, "abs_diff")[
            sample_cols
        ].to_dict("records"),
    }
