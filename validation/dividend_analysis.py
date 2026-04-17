"""Continuous vs discrete dividend impact analysis."""

import numpy as np
import pandas as pd
import yfinance as yf
from datetime import date
from engine.iv_solver import solve_iv


def compute_discrete_dividend_adjustment(
    ticker: str,
    spot: float,
    r: float,
) -> dict:
    """Fetch dividend history and compute PV adjustment.

    Returns dict with dividend timing and PV info.
    """
    t = yf.Ticker(ticker)
    today = date.today()

    divs = t.dividends
    if divs.empty:
        return {
            "has_upcoming_div": False,
            "continuous_yield_q": 0.0,
            "pv_dividend": 0.0,
        }

    last_div_date = divs.index[-1].date()
    last_div_amount = float(divs.iloc[-1])

    # Estimate next ex-div (quarterly)
    from dateutil.relativedelta import relativedelta
    est_next_ex_div = last_div_date + relativedelta(months=3)
    t_to_ex_div = max((est_next_ex_div - today).days / 365, 0)

    pv_div = last_div_amount * np.exp(-r * t_to_ex_div)

    with np.errstate(invalid="ignore"):
        eq_q = -np.log(1 - pv_div / spot) if pv_div < spot else 0.0

    return {
        "has_upcoming_div": True,
        "last_ex_div_date": str(last_div_date),
        "last_div_amount": round(last_div_amount, 4),
        "estimated_next_ex_div": str(est_next_ex_div),
        "t_to_ex_div": round(t_to_ex_div, 4),
        "pv_dividend": round(pv_div, 5),
        "continuous_yield_q": None,
        "equivalent_q_1yr": round(eq_q, 6),
    }


def compare_continuous_vs_discrete_iv(
    iv_chain: pd.DataFrame,
    spot: float,
    r: float,
    div_info: dict,
) -> tuple[pd.DataFrame, dict]:
    """Compare IV under continuous vs discrete dividend adjustment.

    For converged contracts with YF IV available, solve IV using
    discrete dividend adjustment and compare both to Yahoo.

    Returns (detail_df, summary_dict).
    """
    result_rows = []
    pv_div = div_info.get("pv_dividend", 0.0)
    ex_div_t = div_info.get("t_to_ex_div", 0.0)

    converged = iv_chain[
        iv_chain["engine_converged"] &
        iv_chain["implied_vol_yf"].notna()
    ].copy()

    for _, row in converged.iterrows():
        T = float(row["T"])
        S_adj = spot - pv_div if T > ex_div_t and pv_div > 0 else spot

        try:
            disc_result = solve_iv(
                S_or_F=S_adj,
                K=float(row["strike"]),
                T=T,
                r=r,
                market_price=float(row["price_used"]),
                q=0.0,
                option_type=str(row["option_type"]),
                model="bs",
            )
            disc_iv = disc_result["iv"] if disc_result["converged"] else float("nan")
        except Exception:
            disc_iv = float("nan")

        yf_iv = float(row["implied_vol_yf"])
        eng_iv = float(row["engine_iv"])

        result_rows.append({
            "expiry": row["expiry"],
            "option_type": row["option_type"],
            "strike": row["strike"],
            "moneyness": row["moneyness"],
            "T": T,
            "S_adj": round(S_adj, 4),
            "engine_iv_continuous": round(eng_iv, 5),
            "engine_iv_discrete": round(disc_iv, 5) if not np.isnan(disc_iv) else None,
            "yf_iv": round(yf_iv, 5),
            "diff_continuous_vs_yf": round(abs(eng_iv - yf_iv), 5),
            "diff_discrete_vs_yf": round(abs(disc_iv - yf_iv), 5)
                                    if not np.isnan(disc_iv) else None,
        })

    df = pd.DataFrame(result_rows)

    valid = df.dropna(subset=["diff_discrete_vs_yf"])
    summary = {
        "n_compared": len(valid),
        "continuous_mean_diff": round(float(df["diff_continuous_vs_yf"].mean()), 5),
        "discrete_mean_diff": round(float(valid["diff_discrete_vs_yf"].mean()), 5)
                              if len(valid) else None,
        "continuous_pct_lt_3pt": float((df["diff_continuous_vs_yf"] < 0.03).mean()),
        "discrete_pct_lt_3pt": float((valid["diff_discrete_vs_yf"] < 0.03).mean())
                               if len(valid) else None,
        "improvement": None,
    }
    if summary["continuous_mean_diff"] > 0 and summary["discrete_mean_diff"]:
        improvement = (1 - summary["discrete_mean_diff"] /
                       summary["continuous_mean_diff"]) * 100
        summary["improvement"] = round(improvement, 1)

    return df, summary
