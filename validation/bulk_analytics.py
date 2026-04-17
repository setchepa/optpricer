"""Cross-security analytics: surfaces, PCP, skew, American premium, IV decomposition."""

import pandas as pd
import numpy as np
from engine.analytics.surface import build_surface, OptionQuote, SVI_MIN_T


def fit_surfaces_bulk(iv_chain, min_quotes=5, verbose=True):
    """Fit SVI surface per (symbol, expiry) slice with failure classification."""
    converged = iv_chain[
        iv_chain["engine_converged"] &
        iv_chain["engine_iv"].notna() &
        (iv_chain["volume"].fillna(0) > 0)
    ].copy()

    rows = []
    groups = list(converged.groupby(["symbol", "expiry"]))
    for i, ((symbol, expiry), group) in enumerate(groups, 1):
        if verbose and i % 50 == 0:
            print(f"  Surface: {i}/{len(groups)} slices")
        T = float(group["T"].iloc[0])
        n = len(group)

        if n < min_quotes:
            cat, reason = _classify_skip(n, T)
            rows.append(_slice_row(symbol, expiry, group,
                                   skip_category=cat, skip_reason=reason))
            continue

        S = float(group["S"].iloc[0])
        r = float(group["r"].iloc[0])
        q = float(group["q"].iloc[0])
        quotes = [OptionQuote(K=float(row["strike"]), T=T,
                              market_price=float(row["price_used"]),
                              option_type=str(row["option_type"]))
                  for _, row in group.iterrows()]
        try:
            surface = build_surface(quotes=quotes, S=S, r=r, q=q,
                                    model="svi", iv_model="bs")
            if not surface.slices:
                rows.append(_slice_row(symbol, expiry, group,
                                       skip_category="empty_surface"))
                continue
            sl = surface.slices[0]
            skip_cat = None
            if sl.svi_params is None:
                skip_cat = ("T_below_threshold" if sl.svi_skipped_reason
                            else "optimizer_failed")
            rows.append({
                "symbol": symbol, "expiry": expiry, "T": T,
                "sector": group["sector"].iloc[0],
                "asset_class": group["asset_class"].iloc[0],
                "n_quotes": n,
                "svi_converged": sl.svi_params is not None,
                "rmse_vol_pts": round(sl.fit_error * 100, 3) if sl.fit_error else None,
                "atm_iv": round(sl.atm_iv * 100, 2),
                "skew": round(sl.skew * 100, 4),
                "curvature": round(sl.smile_curvature, 6),
                "butterfly_arb": sl.butterfly_arb,
                "svi_skipped": sl.svi_skipped_reason,
                "skip_category": skip_cat,
                "error": None,
            })
        except Exception as e:
            rows.append(_slice_row(symbol, expiry, group,
                                   skip_category="exception",
                                   error=str(e)[:80]))
    return pd.DataFrame(rows)


def _classify_skip(n_quotes, T):
    if T < SVI_MIN_T:
        return "T_below_threshold", f"T={T:.4f} < {SVI_MIN_T}"
    if n_quotes < 5:
        return "insufficient_quotes", f"only {n_quotes} quotes"
    return None, None


def _slice_row(symbol, expiry, group, skip_category=None,
               skip_reason=None, error=None):
    return {"symbol": symbol, "expiry": expiry,
            "T": float(group["T"].iloc[0]) if len(group) else None,
            "sector": group["sector"].iloc[0] if len(group) else "",
            "asset_class": group["asset_class"].iloc[0] if len(group) else "",
            "n_quotes": len(group), "svi_converged": False,
            "rmse_vol_pts": None, "atm_iv": None, "skew": None,
            "curvature": None, "butterfly_arb": False,
            "svi_skipped": skip_reason, "skip_category": skip_category,
            "error": error}


def compute_pcp_bulk(all_contracts, spot_dict):
    """PCP check for liquid matched pairs."""
    liquid = all_contracts[
        (all_contracts["volume"].fillna(0) > 0) &
        all_contracts["moneyness"].between(0.90, 1.10)
    ].copy()
    rows = []
    for symbol, group in liquid.groupby("symbol"):
        S = spot_dict.get(symbol)
        if S is None:
            continue
        for expiry, eg in group.groupby("expiry"):
            calls = eg[eg["option_type"] == "call"].set_index("strike")
            puts = eg[eg["option_type"] == "put"].set_index("strike")
            for K in calls.index.intersection(puts.index):
                c, p = calls.loc[K], puts.loc[K]
                if isinstance(c, pd.DataFrame): c = c.iloc[0]
                if isinstance(p, pd.DataFrame): p = p.iloc[0]
                cm, pm = float(c["mid"]), float(p["mid"])
                if cm <= 0 or pm <= 0:
                    continue
                T, r, q = float(c["T"]), float(c["r"]), float(c["q"])
                viol = abs((cm - pm) - (S * np.exp(-q * T) - K * np.exp(-r * T)))
                spread = (float(c["ask"]) - float(c["bid"])) / 2 + \
                         (float(p["ask"]) - float(p["bid"])) / 2
                rows.append({"symbol": symbol, "pcp_violation": round(viol, 5),
                             "spread_tol": round(spread, 5),
                             "exceeds_spread": viol > spread})
    if not rows:
        return pd.DataFrame()
    pcp = pd.DataFrame(rows)
    return (pcp.groupby("symbol")
            .agg(n_pairs=("pcp_violation", "count"),
                 mean_violation=("pcp_violation", "mean"),
                 max_violation=("pcp_violation", "max"),
                 pct_within_spread=("exceeds_spread", lambda x: (~x).mean()))
            .reset_index()
            .round({"mean_violation": 5, "max_violation": 5, "pct_within_spread": 4})
            .sort_values("pct_within_spread"))


def skew_by_sector(surface_df, outlier_threshold=300.0):
    """Aggregate skew by sector with outlier detection."""
    fitted = surface_df[surface_df["svi_converged"] == True].copy()
    if fitted.empty:
        return pd.DataFrame(), pd.DataFrame()

    fitted["skew_outlier"] = fitted["skew"].abs() > outlier_threshold
    outliers = fitted[fitted["skew_outlier"]].copy()
    clean = fitted[~fitted["skew_outlier"]].copy()

    if clean.empty:
        return pd.DataFrame(), outliers

    summary = (
        clean.groupby("sector")
        .agg(mean_skew_pts=("skew", "mean"), std_skew_pts=("skew", "std"),
             median_skew_pts=("skew", "median"),
             mean_atm_iv=("atm_iv", "mean"), n_slices=("symbol", "count"))
        .round(3).reset_index().sort_values("mean_skew_pts")
    )
    return summary, outliers


def compute_american_premium_bulk(iv_chain, max_contracts=2000, verbose=True):
    """Measure early exercise premium via BS vs CRR IV comparison."""
    from engine.iv_solver import solve_iv

    mask = (
        iv_chain["engine_converged"] &
        (iv_chain["option_type"] == "put") &
        iv_chain["moneyness"].between(0.95, 1.05) &
        (iv_chain["volume"].fillna(0) > 0) &
        iv_chain["T"].between(0.05, 1.0) &
        iv_chain["engine_iv"].notna()
    )
    pool = iv_chain[mask].copy()
    if pool.empty:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()

    if len(pool) > max_contracts:
        if verbose:
            print(f"  Sampling {max_contracts} from {len(pool)} eligible...")
        pool = pool.sample(n=max_contracts, random_state=42)
    elif verbose:
        print(f"  Computing CRR IV for {len(pool)} contracts...")

    crr_ivs = []
    for i, (_, row) in enumerate(pool.iterrows()):
        if verbose and i % 200 == 0 and i > 0:
            print(f"    {i}/{len(pool)} processed...")
        r = solve_iv(S_or_F=float(row["S"]), K=float(row["strike"]),
                     T=float(row["T"]), r=float(row["r"]),
                     market_price=float(row["price_used"]),
                     q=float(row["q"]), option_type="put", model="crr")
        crr_ivs.append(r["iv"] if r["converged"] else None)

    pool["crr_iv"] = crr_ivs
    pool["bs_iv"] = pool["engine_iv"]
    pool["premium_vol_pts"] = (pool["bs_iv"] - pool["crr_iv"]) * 100

    detail = pool.dropna(subset=["crr_iv"]).copy()
    if detail.empty:
        return pd.DataFrame(), pool, pd.DataFrame()

    summary = (
        detail.groupby(["asset_class", "sector"])
        .agg(mean_premium_vol_pts=("premium_vol_pts", "mean"),
             median_premium_vol_pts=("premium_vol_pts", "median"),
             n_contracts=("symbol", "count"),
             n_tickers=("symbol", "nunique"),
             mean_div_yield_pct=("q", lambda x: (x * 100).mean()))
        .round(3).reset_index()
        .sort_values("mean_premium_vol_pts", ascending=False)
    )
    ticker_summary = (
        detail.groupby(["symbol", "asset_class", "sector"])
        .agg(mean_premium=("premium_vol_pts", "mean"),
             n=("symbol", "count"),
             div_yield_pct=("q", lambda x: (x * 100).mean()))
        .round(3).reset_index()
        .sort_values("mean_premium", ascending=False)
    )
    if verbose:
        print(f"  CRR convergence: {len(detail)}/{len(pool)} "
              f"({len(detail) / len(pool) * 100:.1f}%)")
    return summary, detail, ticker_summary


def decompose_iv_agreement(iv_chain):
    """Decompose IV vs Yahoo disagreement into day-count, dividend, and noise."""
    from datetime import date
    from engine.iv_solver_vectorized import solve_iv_batch_vec

    chain = iv_chain[
        iv_chain["engine_converged"] &
        iv_chain["implied_vol_yf"].notna() &
        (iv_chain["volume"].fillna(0) > 0) &
        iv_chain["moneyness"].between(0.90, 1.10)
    ].copy()
    if chain.empty:
        return {}

    diff_base = chain["iv_diff_vs_yf"].abs()
    pct_base = float((diff_base < 0.03).mean())

    # Dividend effect
    low_div = chain[chain["q"] < 0.01]
    high_div = chain[chain["q"] >= 0.01]
    pct_low = float((low_div["iv_diff_vs_yf"].abs() < 0.03).mean()) if len(low_div) else None
    pct_high = float((high_div["iv_diff_vs_yf"].abs() < 0.03).mean()) if len(high_div) else None

    # Business-day T
    today = date.today()
    bus_T = []
    for _, row in chain.iterrows():
        try:
            exp = date.fromisoformat(str(row["expiry"]))
            bus_T.append(max(1, int(np.busday_count(today, exp))) / 252.0)
        except Exception:
            bus_T.append(float(row["T"]))
    chain["T_bus"] = bus_T

    bus_contracts = [{
        "S_or_F": float(row["S"]), "K": float(row["strike"]),
        "T": float(row["T_bus"]), "r": float(row["r"]),
        "q": float(row["q"]), "market_price": float(row["price_used"]),
        "option_type": str(row["option_type"]), "model": "bs",
    } for _, row in chain.iterrows()]
    bus_results = solve_iv_batch_vec(bus_contracts)
    chain["iv_bus"] = [r["iv"] if r["converged"] else None for r in bus_results]
    chain["diff_bus"] = (chain["iv_bus"].astype(float) -
                          chain["implied_vol_yf"].astype(float)).abs()
    pct_bus = float((chain["diff_bus"].dropna() < 0.03).mean())

    # Corrected decomposition
    total_disagreement_pp = (1 - pct_base) * 100
    day_count_pp = max(0, (pct_bus - pct_base) * 100)  # 0 if bus-day is worse
    dividend_pp = ((pct_low - pct_high) * 100
                   if pct_low and pct_high else 0)
    irreducible_pp = max(0, total_disagreement_pp - day_count_pp - dividend_pp)

    return {
        "baseline_within_3pt": round(pct_base, 4),
        "business_day_within_3pt": round(pct_bus, 4),
        "component1_day_count_improvement_pp": round((pct_bus - pct_base) * 100, 2),
        "low_dividend_within_3pt": round(pct_low, 4) if pct_low else None,
        "high_dividend_within_3pt": round(pct_high, 4) if pct_high else None,
        "component2_dividend_gap_pp": round(dividend_pp, 2),
        "n_low_div_contracts": len(low_div),
        "n_high_div_contracts": len(high_div),
        "total_disagreement_pp": round(total_disagreement_pp, 2),
        "day_count_component_pp": round(day_count_pp, 2),
        "dividend_component_pp": round(dividend_pp, 2),
        "irreducible_noise_estimate_pp": round(irreducible_pp, 2),
    }
