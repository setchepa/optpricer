"""Generate bulk validation report with all analytics sections."""

import pandas as pd
from tabulate import tabulate
from datetime import datetime
import os

from validation.bulk_iv_runner import FAILURE_INTERPRETATIONS


def print_bulk_report(fetch_results, iv_summary, surface_df,
                      pcp_summary, skew_df, all_contracts, iv_chain,
                      skew_outliers=None, premium_summary=None,
                      ticker_premium=None, iv_decomp=None):
    print("\n" + "=" * 72)
    print(" OPTIONS ENGINE — BULK VALIDATION REPORT (v2)")
    print("=" * 72)
    print(f" Run: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

    n_ok = sum(1 for r in fetch_results if r["success"])
    n_fail = sum(1 for r in fetch_results if not r["success"])
    print(f"\n-- DATA ACQUISITION {'-' * 51}")
    print(f" Tickers: {n_ok}/{n_ok + n_fail} succeeded")
    print(f" Contracts: {len(all_contracts):,}")
    if n_fail:
        failed = [r["symbol"] for r in fetch_results if not r["success"]]
        print(f" Failed: {', '.join(failed[:20])}")

    # -- IV EXTRACTION --
    if not iv_summary.empty:
        total_c = iv_summary["n_contracts"].sum()
        total_conv = iv_summary["n_converged"].sum()
        rate = total_conv / total_c if total_c else 0
        print(f"\n-- IV EXTRACTION {'-' * 54}")
        print(f" Convergence: {total_conv:,}/{total_c:,} ({rate * 100:.1f}%)")

        worst = iv_summary.nsmallest(10, "convergence_rate")
        cols = ["symbol", "asset_class", "sector", "n_contracts",
                "convergence_rate", "dominant_failure"]
        avail = [c for c in cols if c in worst.columns]
        print(f"\n Lowest convergence (10):")
        print(tabulate(worst[avail].values, headers=avail,
                       tablefmt="simple", floatfmt=".3f"))

        # IV failure breakdown
        fail_cols = [c for c in iv_summary.columns if c.startswith("fail_")]
        if fail_cols:
            print(f"\n-- IV FAILURE BREAKDOWN {'-' * 47}")
            for col in fail_cols:
                total = int(iv_summary[col].sum())
                if total == 0:
                    continue
                err_name = col.replace("fail_", "")
                interp = FAILURE_INTERPRETATIONS.get(err_name, "")
                top5 = (iv_summary[iv_summary[col] > 0]
                        .nlargest(5, col)[["symbol", col]]
                        .values.tolist())
                top_str = ", ".join(f"{s}({int(n)})" for s, n in top5)
                print(f"\n {err_name}: {total} contracts")
                print(f"   Top: {top_str}")
                if interp:
                    print(f"   → {interp}")

        # IV vs Yahoo by class
        cls = iv_summary.groupby("asset_class").agg(
            diff=("mean_iv_diff_vs_yf", "mean"),
            w3=("pct_within_3pt", "mean"),
            n=("symbol", "count")).round(4)
        print(f"\n IV vs Yahoo by class:")
        print(tabulate(cls.reset_index().values,
                       headers=["Class", "Mean diff", "Within 3pt", "N"],
                       tablefmt="simple", floatfmt=".4f"))

    # -- SVI SURFACE --
    if not surface_df.empty:
        fitted = surface_df[surface_df["svi_converged"] == True]
        print(f"\n-- VOL SURFACE {'-' * 56}")
        print(f" Slices: {len(surface_df)}, SVI converged: {len(fitted)}")
        if len(fitted):
            print(f" Mean RMSE: {fitted['rmse_vol_pts'].mean():.3f} vol pts")
            print(f" Butterfly arb flags: {surface_df['butterfly_arb'].sum()}")

        # SVI failure breakdown
        if "skip_category" in surface_df.columns:
            cats = surface_df["skip_category"].value_counts()
            n_conv = (surface_df["svi_converged"] == True).sum()
            print(f"\n SVI slice breakdown:")
            print(f"   converged:            {n_conv} "
                  f"({n_conv / len(surface_df) * 100:.1f}%)")
            for cat, count in cats.items():
                if cat is None:
                    continue
                print(f"   {cat}: {count} "
                      f"({count / len(surface_df) * 100:.1f}%)")

    # -- SKEW --
    if skew_df is not None and not skew_df.empty:
        print(f"\n-- SKEW BY SECTOR {'-' * 53}")
        cols = [c for c in ["sector", "mean_skew_pts", "median_skew_pts",
                            "mean_atm_iv", "n_slices"] if c in skew_df.columns]
        print(tabulate(skew_df[cols].values, headers=cols,
                       tablefmt="simple", floatfmt=".3f"))

    if skew_outliers is not None and not skew_outliers.empty:
        print(f"\n-- SKEW OUTLIERS ({len(skew_outliers)} slices excluded) "
              f"{'-' * 30}")
        out_cols = ["symbol", "expiry", "T", "skew", "n_quotes", "sector"]
        avail = [c for c in out_cols if c in skew_outliers.columns]
        top = skew_outliers.sort_values("skew", key=abs, ascending=False).head(10)
        print(tabulate(top[avail].values, headers=avail,
                       tablefmt="simple", floatfmt=".3f"))

    # -- PCP --
    if not pcp_summary.empty:
        pcp_rate = pcp_summary["pct_within_spread"].mean()
        print(f"\n-- PUT-CALL PARITY {'-' * 52}")
        print(f" Mean within bid-ask: {pcp_rate * 100:.1f}%")

    # -- AMERICAN PREMIUM --
    if premium_summary is not None and not premium_summary.empty:
        print(f"\n-- AMERICAN EARLY EXERCISE PREMIUM {'-' * 36}")
        print(f" Method: bs_iv - crr_iv on liquid near-ATM puts")
        cols = ["asset_class", "sector", "mean_premium_vol_pts",
                "median_premium_vol_pts", "n_contracts", "mean_div_yield_pct"]
        avail = [c for c in cols if c in premium_summary.columns]
        print(tabulate(premium_summary[avail].values, headers=avail,
                       tablefmt="simple", floatfmt=".3f"))

    if ticker_premium is not None and not ticker_premium.empty:
        print(f"\n Top 10 tickers by early exercise bias:")
        print(tabulate(
            ticker_premium.head(10)[["symbol", "sector", "mean_premium",
                                     "n", "div_yield_pct"]].values,
            headers=["Symbol", "Sector", "Premium", "N", "Div%"],
            tablefmt="simple", floatfmt=".3f"))

        corr = ticker_premium["mean_premium"].corr(
            ticker_premium["div_yield_pct"])
        if not pd.isna(corr):
            print(f"\n Correlation: premium vs div yield = {corr:.3f}")

    # -- IV DECOMPOSITION --
    if iv_decomp:
        print(f"\n-- IV AGREEMENT DECOMPOSITION {'-' * 41}")
        print(f" Baseline (calendar/365):     "
              f"{iv_decomp['baseline_within_3pt'] * 100:.1f}% within 3 pts")
        print(f" Business-day T:              "
              f"{iv_decomp['business_day_within_3pt'] * 100:.1f}% within 3 pts")
        dc_pp = iv_decomp.get("component1_day_count_improvement_pp", 0)
        print(f" Day-count effect:            "
              f"{dc_pp:+.1f} pp "
              f"({'worse' if dc_pp < 0 else 'better'})")
        if iv_decomp.get("low_dividend_within_3pt"):
            print(f" Low-div (q<1%):              "
                  f"{iv_decomp['low_dividend_within_3pt'] * 100:.1f}% "
                  f"(n={iv_decomp['n_low_div_contracts']})")
        if iv_decomp.get("high_dividend_within_3pt"):
            print(f" High-div (q>=1%):            "
                  f"{iv_decomp['high_dividend_within_3pt'] * 100:.1f}% "
                  f"(n={iv_decomp['n_high_div_contracts']})")

        total = iv_decomp.get("total_disagreement_pp", 0)
        dc = iv_decomp.get("day_count_component_pp", 0)
        div = iv_decomp.get("dividend_component_pp", 0)
        irred = iv_decomp.get("irreducible_noise_estimate_pp", 0)

        print(f"\n Disagreement decomposition ({total:.1f}pp total):")
        print(f"   Day-count convention:   {dc:+.1f}pp")
        print(f"   Dividend modeling gap:  {div:.1f}pp")
        print(f"   Yahoo methodology:      ~{irred:.1f}pp (irreducible)")
        print()
        if dc < 2:
            print(f"   Day-count: negligible. Keep calendar/365.")
        if div > 10:
            print(f"   Dividend: {div:.1f}pp gap — discrete handling recommended")
            print(f"   for bond ETFs (TLT, HYG, IEF, AGG, LQD).")
        else:
            print(f"   Dividend: {div:.1f}pp gap — continuous yield adequate.")
        print(f"   Yahoo noise: ~{irred:.1f}pp — not fixable on our side.")

    # -- SCORECARD --
    print(f"\n-- SCORECARD {'-' * 58}")
    if not iv_summary.empty:
        conv = iv_summary["convergence_rate"].mean()
        yf = iv_summary["pct_within_3pt"].dropna().mean()
        pcp = pcp_summary["pct_within_spread"].mean() if not pcp_summary.empty else 0
        rmse = (surface_df[surface_df["svi_converged"] == True]["rmse_vol_pts"].mean()
                if not surface_df.empty else None)

        def s(v, g, w):
            return "PASS" if v >= g else ("WARN" if v >= w else "FAIL")

        rows = [
            ["IV convergence", f"{conv * 100:.1f}%", s(conv, 0.90, 0.80)],
            ["IV vs Yahoo <3pt", f"{yf * 100:.1f}%", s(yf, 0.80, 0.65)],
            ["PCP within spread", f"{pcp * 100:.1f}%", s(pcp, 0.70, 0.55)],
            ["Mean SVI RMSE", f"{rmse:.2f} pts" if rmse else "—",
             "PASS" if rmse and rmse < 2.0 else "WARN"],
        ]
        print(tabulate(rows, headers=["Check", "Value", "Status"],
                       tablefmt="simple"))
    print("\n" + "=" * 72)


def save_results(iv_summary, surface_df, pcp_summary,
                 all_contracts, iv_chain, premium_detail=None,
                 skew_outliers=None, output_dir="results"):
    os.makedirs(output_dir, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    iv_summary.to_csv(f"{output_dir}/iv_summary_{ts}.csv", index=False)
    if not surface_df.empty:
        surface_df.to_csv(f"{output_dir}/surface_{ts}.csv", index=False)
    if not pcp_summary.empty:
        pcp_summary.to_csv(f"{output_dir}/pcp_{ts}.csv", index=False)
    if premium_detail is not None and not premium_detail.empty:
        premium_detail.to_csv(f"{output_dir}/american_premium_{ts}.csv",
                              index=False)
    if skew_outliers is not None and not skew_outliers.empty:
        skew_outliers.to_csv(f"{output_dir}/skew_outliers_{ts}.csv",
                             index=False)
    print(f"Results saved to {output_dir}/ ({ts})")
