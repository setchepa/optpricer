#!/usr/bin/env python3
"""Compare BS European IV vs BAW American IV on SPY real data.

The correct comparison: extract IV from the same market price using
both models. The spread IS the early exercise bias in European IV.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import pandas as pd
from tabulate import tabulate

from engine.models.baw import baw_price
from engine.models.black_scholes import bs_price
from engine.iv_solver import solve_iv
from validation.data_fetcher import fetch_options_chain

print("=" * 68)
print(" BS EUROPEAN IV vs BAW AMERICAN IV ON SPY REAL DATA")
print("=" * 68)

snap = fetch_options_chain("SPY", max_expiries=2)
S = snap.spot
r = snap.risk_free_rate
q = snap.dividend_yield
chain = snap.chain.copy()
print(f"SPY spot: {S:.2f}, r={r:.4f}, q={q:.4f}")

# Focus on liquid contracts
chain["moneyness"] = chain["strike"] / S
liquid = chain[
    (chain["volume"].fillna(0) > 0) &
    (chain["mid"] > 0.05) &
    (chain["moneyness"].between(0.92, 1.08))
].copy()
print(f"Liquid contracts: {len(liquid)}")

rows = []
for _, row in liquid.iterrows():
    K = float(row["strike"])
    T = float(row["T"])
    mp = float(row["mid"])
    ot = str(row["option_type"])

    bs_result = solve_iv(S_or_F=S, K=K, T=T, r=r,
                         market_price=mp, q=q,
                         option_type=ot, model="bs")
    baw_result = solve_iv(S_or_F=S, K=K, T=T, r=r,
                          market_price=mp, q=q,
                          option_type=ot, model="baw")

    if not (bs_result["converged"] and baw_result["converged"]):
        continue

    bs_iv = bs_result["iv"]
    baw_iv = baw_result["iv"]

    bs_reprice = bs_price(S=S, K=K, T=T, r=r, sigma=bs_iv,
                          q=q, option_type=ot)
    baw_reprice = baw_price(S=S, K=K, T=T, r=r, sigma=baw_iv,
                            q=q, option_type=ot)

    rows.append({
        "expiry": row["expiry"],
        "option_type": ot,
        "strike": K,
        "moneyness": round(float(row["moneyness"]), 4),
        "T": T,
        "market_mid": round(mp, 4),
        "bs_iv": round(bs_iv, 5),
        "baw_iv": round(baw_iv, 5),
        "iv_bias": round(bs_iv - baw_iv, 5),
        "bs_reprice_err": round(abs(bs_reprice - mp), 6),
        "baw_reprice_err": round(abs(baw_reprice - mp), 6),
    })

df = pd.DataFrame(rows)
print(f"Both converged: {len(df)}")

if df.empty:
    print("No contracts with both solvers converging. Exiting.")
    sys.exit(0)

df["mono_bucket"] = pd.cut(df["moneyness"],
    bins=[0.92, 0.97, 1.03, 1.08],
    labels=["itm", "atm", "otm"])

print(f"\n{'Bucket':<8} {'Type':<6} {'n':>4} "
      f"{'Mean BS IV':>11} {'Mean BAW IV':>12} "
      f"{'Bias (BS-BAW)':>14} {'Max bias':>10}")
print("-" * 68)

for (bucket, ot), group in df.groupby(["mono_bucket", "option_type"],
                                       observed=True):
    if len(group) == 0:
        continue
    print(f"{str(bucket):<8} {ot:<6} {len(group):>4} "
          f"{group['bs_iv'].mean() * 100:>10.2f}% "
          f"{group['baw_iv'].mean() * 100:>11.2f}% "
          f"{group['iv_bias'].mean() * 100:>+13.3f}% "
          f"{group['iv_bias'].abs().max() * 100:>9.3f}%")

mean_bias = df["iv_bias"].mean() * 100
put_bias = df[df["option_type"] == "put"]["iv_bias"].mean() * 100
call_bias = df[df["option_type"] == "call"]["iv_bias"].mean() * 100

print(f"\nOverall mean bias:    {mean_bias:+.3f} vol pts "
      f"({'BS overstates' if mean_bias > 0 else 'BS understates'} vol)")
print(f"Put bias:             {put_bias:+.3f} vol pts")
print(f"Call bias:            {call_bias:+.3f} vol pts")

print(f"\nReprice accuracy (both should be near zero):")
print(f"  BS reprice mean error:  {df['bs_reprice_err'].mean():.2e}")
print(f"  BAW reprice mean error: {df['baw_reprice_err'].mean():.2e}")

print(f"\n{'='*68}")
if abs(put_bias) > 0.5:
    print(f"FINDING: European BS overstates SPY put IV by ~{put_bias:.2f} vol pts")
    print(f"  This is the early exercise bias absorbed into vol.")
    print(f"  API documentation should note this limitation.")
else:
    print("FINDING: Early exercise bias is < 0.5 vol pts on liquid SPY.")
    print("  European BS formula is adequate for IV extraction.")
print("=" * 68)
