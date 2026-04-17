#!/usr/bin/env python3
"""Real-data validation for the options pricing engine.

Usage:
  python scripts/run_real_data_validation.py
  python scripts/run_real_data_validation.py --ticker AAPL
  python scripts/run_real_data_validation.py --ticker SPY --expiries 6
  python scripts/run_real_data_validation.py --save results/spy_validation.csv
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from tabulate import tabulate

from validation.data_fetcher import fetch_options_chain
from validation.iv_runner import run_iv_on_chain, summarize_iv_results
from validation.parity_checker import check_parity_real, summarize_parity
from validation.surface_analyzer import analyze_vol_surface
from validation.report import print_report
from validation.liquid_parity import check_parity_by_liquidity
from validation.solver_audit import audit_newton_quality
from validation.dividend_analysis import (compute_discrete_dividend_adjustment,
                                          compare_continuous_vs_discrete_iv)
from validation.outlier_analysis import analyze_outliers


def main():
    parser = argparse.ArgumentParser(
        description="Validate options engine against real market data"
    )
    parser.add_argument("--ticker", default="SPY",
                        help="Ticker symbol (default: SPY)")
    parser.add_argument("--expiries", type=int, default=4,
                        help="Number of expiries to fetch (default: 4)")
    parser.add_argument("--use-last", action="store_true",
                        help="Use last trade price instead of mid")
    parser.add_argument("--save", default=None,
                        help="Save detailed chain CSV to this path")
    args = parser.parse_args()

    print(f"\nFetching {args.ticker} options chain "
          f"({args.expiries} expiries)...")
    snapshot = fetch_options_chain(ticker=args.ticker,
                                  max_expiries=args.expiries)
    print(f"  Spot: {snapshot.spot:.4f}")
    print(f"  Contracts fetched: {len(snapshot.chain)}")
    print(f"  Expiries: {', '.join(snapshot.expiries_used)}")

    print("Running IV solver on full chain...")
    iv_chain = run_iv_on_chain(snapshot, use_mid=not args.use_last)
    iv_summary = summarize_iv_results(iv_chain)
    print(f"  Converged: {iv_summary['converged']}/"
          f"{iv_summary['total_contracts']}")

    print("Checking put-call parity...")
    parity_df = check_parity_real(snapshot)
    parity_summary = summarize_parity(parity_df)

    print("Analyzing vol surface...")
    surface = analyze_vol_surface(iv_chain)

    print_report(snapshot, iv_chain, iv_summary,
                 parity_df, parity_summary, surface)

    # ── Analysis 1: Liquid-core PCP ──────────────────────────────────────
    print("\n-- PCP BY LIQUIDITY TIER " + "-" * 43)
    liquid_pcp = check_parity_by_liquidity(snapshot, parity_df)
    for tier, data in liquid_pcp.items():
        if data.get("n", 0) == 0:
            continue
        print(f"\n {tier.upper().replace('_', ' ')} (n={data['n']}):")
        print(f"   PCP within bid-ask:   "
              f"{data['pct_within_spread'] * 100:.1f}%")
        print(f"   Mean violation:       {data['mean_violation']:.5f}")
        print(f"   Median spread:        {data['median_spread']:.5f}")

    # ── Analysis 2: Newton convergence audit ─────────────────────────────
    print("\n-- NEWTON CONVERGENCE AUDIT " + "-" * 41)
    audit = audit_newton_quality(iv_chain, snapshot)
    print(f" Contracts audited:      {audit['contracts_audited']}")
    print(f" Max residual:           {audit['max_residual']:.2e}")
    print(f" Mean residual:          {audit['mean_residual']:.2e}")
    print(f" Residual < 1e-4:        {audit['pct_below_1e4'] * 100:.1f}%")
    print(f" Residual < 1e-6:        {audit['pct_below_1e6'] * 100:.1f}%")
    print(f" Any >1% relative error: {audit['any_above_1pct_rel']}")
    print(f" Newton only:            {audit['newton_only']}")
    print(f" Brent fallbacks:        {audit['brent_was_needed']}")

    if audit["worst_10"]:
        print("\n Worst 10 residuals:")
        rows = [[w["expiry"], w["option_type"], w["strike"],
                 w["moneyness"], w["market_price"],
                 w["repriced"], f"{w['residual']:.2e}"]
                for w in audit["worst_10"]]
        print(tabulate(rows,
                       headers=["Expiry", "Type", "Strike", "K/S",
                                "Mkt price", "Repriced", "Residual"],
                       tablefmt="simple", floatfmt=".4f"))

    # ── Analysis 3: Dividend analysis (for dividend-paying stocks) ───────
    print("\n-- DIVIDEND MODELING ANALYSIS " + "-" * 38)
    try:
        div_info = compute_discrete_dividend_adjustment(
            ticker=snapshot.ticker, spot=snapshot.spot,
            r=snapshot.risk_free_rate)
        if div_info.get("has_upcoming_div"):
            print(f" Next estimated ex-div: "
                  f"{div_info.get('estimated_next_ex_div')}")
            print(f" Last dividend amount:  "
                  f"${div_info.get('last_div_amount', 0):.4f}")
            print(f" PV of next dividend:   "
                  f"${div_info.get('pv_dividend', 0):.4f}")
            print(f" Equivalent cont. q:    "
                  f"{div_info.get('equivalent_q_1yr', 0):.5f}")

            disc_df, disc_summary = compare_continuous_vs_discrete_iv(
                iv_chain, snapshot.spot, snapshot.risk_free_rate, div_info)
            print(f"\n IV agreement vs Yahoo (continuous): "
                  f"{disc_summary['continuous_pct_lt_3pt'] * 100:.1f}% "
                  f"within 3 pts")
            if disc_summary["discrete_pct_lt_3pt"] is not None:
                print(f" IV agreement vs Yahoo (discrete):   "
                      f"{disc_summary['discrete_pct_lt_3pt'] * 100:.1f}% "
                      f"within 3 pts")
                print(f" Improvement from discrete dividend: "
                      f"{disc_summary['improvement']}%")
            else:
                print(" Discrete IV: no valid comparisons")
        else:
            print(f" {snapshot.ticker}: no dividend history found")
    except Exception as e:
        print(f" Dividend analysis skipped: {e}")

    # ── Analysis 4: Outlier investigation ────────────────────────────────
    print("\n-- OUTLIER ANALYSIS (|engine IV - YF IV| > 3 pts) " + "-" * 19)
    outliers = analyze_outliers(iv_chain)
    if outliers.get("n_outliers", 0) > 0:
        print(f" Outlier count:          {outliers['n_outliers']}")
        print(f" Outlier rate:           "
              f"{outliers['outlier_rate'] * 100:.1f}%")
        print(f" In deep OTM/ITM:       "
              f"{outliers['deep_otm_itm_fraction'] * 100:.1f}%")
        print(f" Type asymmetry flag:    {outliers['type_asymmetry_flag']}")
        print(f" Root cause assessment:  {outliers['root_cause']}")
        print(f"\n Outlier rate by expiry:")
        for exp, rate in outliers["outlier_by_expiry"].items():
            print(f"   {exp}: {rate * 100:.1f}%")
        print(f"\n Outlier rate by type:")
        for t, rate in outliers["outlier_by_type"].items():
            print(f"   {t}: {rate * 100:.1f}%")
    else:
        print(" No outliers found (all within 3 vol pts of Yahoo)")

    print("\n" + "=" * 68)

    if args.save:
        Path(args.save).parent.mkdir(parents=True, exist_ok=True)
        iv_chain.to_csv(args.save, index=False)
        print(f"Detailed chain saved to {args.save}")


if __name__ == "__main__":
    main()
