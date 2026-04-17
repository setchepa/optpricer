#!/usr/bin/env python3
"""Quantify the American early exercise premium by comparing
SPY (American) vs SPX (European) implied vols."""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
from validation.data_fetcher import fetch_options_chain
from validation.iv_runner import run_iv_on_chain
from engine.models.black_scholes import bs_price

print("=" * 68)
print(" AMERICAN PREMIUM ANALYSIS: SPY (American) vs SPX (European)")
print("=" * 68)

# Step 1: Fetch both chains
print("\nFetching SPY (American-style)...")
spy = fetch_options_chain("SPY", max_expiries=2)
print(f"  SPY spot: {spy.spot:.2f}, {len(spy.chain)} contracts")

print("Fetching SPX (European-style)...")
try:
    spx = fetch_options_chain("^SPX", max_expiries=2)
    print(f"  SPX spot: {spx.spot:.2f}, {len(spx.chain)} contracts")
    has_spx = True
except Exception as e:
    print(f"  SPX fetch failed: {e}")
    print("  Falling back to SPY-only analysis using BAW model")
    has_spx = False

# Step 2: Run IV solver
print("\nRunning IV solver on SPY chain...")
spy_chain = run_iv_on_chain(spy, use_mid=True)
spy_atm = spy_chain[
    spy_chain["engine_converged"] &
    (spy_chain["moneyness"] >= 0.97) &
    (spy_chain["moneyness"] <= 1.03)
].copy()

if has_spx:
    print("Running IV solver on SPX chain...")
    spx_chain = run_iv_on_chain(spx, use_mid=True)
    spx_atm = spx_chain[
        spx_chain["engine_converged"] &
        (spx_chain["moneyness"] >= 0.97) &
        (spx_chain["moneyness"] <= 1.03)
    ].copy()

    ratio = spx.spot / spy.spot
    print(f"\nSPX/SPY ratio: {ratio:.4f}")

    # Step 3: Compare ATM IVs
    print(f"\n{'Expiry':<14} {'T':>6} {'SPY ATM IV':>12} {'SPX ATM IV':>12} "
          f"{'Diff (pts)':>12} {'Interpretation'}")
    print("-" * 72)

    common_expiries = sorted(
        set(spy_atm["expiry"]) & set(spx_atm["expiry"]))

    for expiry in common_expiries:
        spy_iv = float(spy_atm[spy_atm["expiry"] == expiry]["engine_iv"].median())
        spx_iv = float(spx_atm[spx_atm["expiry"] == expiry]["engine_iv"].median())
        T = float(spy_atm[spy_atm["expiry"] == expiry]["T"].iloc[0])
        diff = spy_iv - spx_iv
        interp = ("early exercise premium present" if abs(diff) > 0.005
                  else "negligible premium")
        print(f"{expiry:<14} {T:>6.3f} {spy_iv * 100:>11.2f}% "
              f"{spx_iv * 100:>11.2f}% {diff * 100:>+11.2f}% {interp}")

    if not common_expiries:
        print("  No matching expiries found between SPY and SPX")

# Step 4: BAW early exercise premium estimate
print(f"\n{'='*68}")
print(" EARLY EXERCISE PREMIUM ESTIMATE (BAW model on SPY puts)")
print(f"{'='*68}")

from engine.models.baw import baw_price

spy_puts = spy_chain[
    spy_chain["engine_converged"] &
    spy_chain["option_type"].eq("put") &
    (spy_chain["moneyness"] >= 0.95) &
    (spy_chain["moneyness"] <= 1.05)
]

print(f"\n{'Expiry':<14} {'T':>6} {'Strike':>8} {'K/S':>6} {'Mkt mid':>10} "
      f"{'Euro (BS)':>10} {'Amer (BAW)':>11} {'Premium $':>10}")
print("-" * 78)

total_premium = []
for expiry in sorted(spy_puts["expiry"].unique()):
    sub = spy_puts[spy_puts["expiry"] == expiry]
    for _, row in sub.head(3).iterrows():
        T = float(row["T"])
        K = float(row["strike"])
        S = spy.spot
        r = spy.risk_free_rate
        q = spy.dividend_yield
        iv = float(row["engine_iv"])
        mp = float(row["price_used"])

        euro = bs_price(S=S, K=K, T=T, r=r, sigma=iv, q=q,
                        option_type="put")
        amer = baw_price(S=S, K=K, T=T, r=r, sigma=iv, q=q,
                         option_type="put")
        premium = amer - euro
        total_premium.append(premium)

        print(f"{expiry:<14} {T:>6.3f} {K:>8.0f} {K/S:>6.3f} {mp:>10.4f} "
              f"{euro:>10.4f} {amer:>11.4f} {premium:>10.4f}")

mean_prem = np.mean(total_premium) if total_premium else 0
print(f"\nMean BAW early exercise premium on near-ATM puts: ${mean_prem:.4f}")

# Step 5: Compare BAW premium to PCP violation
print(f"\n{'='*68}")
print(" VERDICT")
print(f"{'='*68}")
print(f"\n  Observed PCP violation (liquid core): ~$2.03")
print(f"  BAW early exercise premium (ATM puts): ${mean_prem:.4f}")

if mean_prem > 0.5:
    print(f"\n  The BAW premium (${mean_prem:.2f}) partially explains the "
          f"PCP violation.")
    print("  The remainder is likely the American exercise style that BAW's")
    print("  quadratic approximation underestimates.")
else:
    print(f"\n  BAW's quadratic approximation gives near-zero premium for")
    print("  these parameters. The $2.03 PCP violation is likely due to:")
    print("  1. American early exercise premium (BAW underestimates)")
    print("  2. Discrete dividend timing vs continuous yield modeling")
    print("  3. Bid-ask bounce in the options chain")

print(f"\n  Implication for the API:")
print("    - Document european_only limitation")
print("    - BAW added but with known limitations on near-ATM puts")
print("    - Consider binomial tree for production American pricing")
print("=" * 68)
