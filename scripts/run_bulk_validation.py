#!/usr/bin/env python3
"""Bulk options engine validation — 100 securities (v2)."""
import argparse
import sys
import logging
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
logging.basicConfig(level=logging.WARNING, format="%(levelname)s: %(message)s")

from validation.universe import UNIVERSE
from validation.bulk_fetcher import fetch_all_tickers
from validation.bulk_iv_runner import run_iv_bulk, iv_summary_by_ticker
from validation.bulk_analytics import (
    fit_surfaces_bulk, compute_pcp_bulk, skew_by_sector,
    compute_american_premium_bulk, decompose_iv_agreement,
)
from validation.bulk_report import print_bulk_report, save_results
import pandas as pd


def main():
    parser = argparse.ArgumentParser(description="Bulk validation v2")
    parser.add_argument("--tickers", nargs="+", default=None)
    parser.add_argument("--class", dest="asset_class", default=None)
    parser.add_argument("--sector", default=None)
    parser.add_argument("--skip-surface", action="store_true")
    parser.add_argument("--skip-american-premium", action="store_true")
    parser.add_argument("--skip-iv-decomp", action="store_true")
    parser.add_argument("--liquid-only", action="store_true")
    parser.add_argument("--save", action="store_true")
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--premium-max", type=int, default=2000)
    args = parser.parse_args()

    universe = UNIVERSE[:]
    if args.tickers:
        universe = [u for u in universe if u["symbol"] in args.tickers]
    if args.asset_class:
        universe = [u for u in universe if u["class"] == args.asset_class]
    if args.sector:
        universe = [u for u in universe if u["sector"] == args.sector]

    seen, clean = set(), []
    for u in universe:
        if u["symbol"] not in seen:
            seen.add(u["symbol"])
            clean.append(u)
    universe = clean

    print(f"\nBulk validation v2: {len(universe)} tickers")

    # Layer 1: Fetch
    print(f"\n[1/4] Fetching options chains...")
    fetch_results, all_contracts = fetch_all_tickers(
        universe=universe, max_workers=args.workers)
    if all_contracts.empty:
        print("ERROR: No contracts fetched.")
        sys.exit(1)
    print(f"      Total contracts: {len(all_contracts):,}")

    # Layer 2: IV extraction
    print(f"\n[2/4] Extracting implied volatilities...")
    iv_chain = run_iv_bulk(all_contracts, use_mid=True,
                           liquid_only=args.liquid_only)
    iv_summary = iv_summary_by_ticker(iv_chain)
    n_conv = iv_chain["engine_converged"].sum()
    print(f"      Converged: {n_conv:,}/{len(iv_chain):,} "
          f"({n_conv / len(iv_chain) * 100:.1f}%)")

    # Layer 3: Analytics
    print(f"\n[3/4] Running analytics...")

    # Surface
    surface_df = pd.DataFrame()
    skew_df = pd.DataFrame()
    skew_outliers = pd.DataFrame()
    if not args.skip_surface:
        print("      Fitting SVI surfaces...")
        surface_df = fit_surfaces_bulk(iv_chain, verbose=True)
        result = skew_by_sector(surface_df)
        if isinstance(result, tuple) and len(result) == 2:
            skew_df, skew_outliers = result
        else:
            skew_df = result
    else:
        print("      Surface fitting skipped.")

    # PCP
    print("      Checking put-call parity...")
    spot_dict = {r["symbol"]: r["spot"]
                 for r in fetch_results if r["success"]}
    pcp_summary = compute_pcp_bulk(all_contracts, spot_dict)

    # American premium
    premium_summary = pd.DataFrame()
    premium_detail = pd.DataFrame()
    ticker_premium = pd.DataFrame()
    if not args.skip_american_premium:
        print("      Computing American early exercise premiums...")
        result = compute_american_premium_bulk(
            iv_chain, max_contracts=args.premium_max, verbose=True)
        if len(result) == 3:
            premium_summary, premium_detail, ticker_premium = result

    # IV decomposition
    iv_decomp = {}
    if not args.skip_iv_decomp:
        print("      Decomposing IV vs Yahoo disagreement...")
        iv_decomp = decompose_iv_agreement(iv_chain)

    # Layer 4: Report
    print(f"\n[4/4] Generating report...")
    print_bulk_report(
        fetch_results=fetch_results,
        iv_summary=iv_summary,
        surface_df=surface_df,
        pcp_summary=pcp_summary,
        skew_df=skew_df,
        all_contracts=all_contracts,
        iv_chain=iv_chain,
        skew_outliers=skew_outliers,
        premium_summary=premium_summary,
        ticker_premium=ticker_premium,
        iv_decomp=iv_decomp,
    )

    if args.save:
        save_results(iv_summary, surface_df, pcp_summary,
                     all_contracts, iv_chain,
                     premium_detail=premium_detail,
                     skew_outliers=skew_outliers)


if __name__ == "__main__":
    main()
