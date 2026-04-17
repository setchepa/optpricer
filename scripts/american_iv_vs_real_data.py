#!/usr/bin/env python3
"""Compare BS European IV vs CRR American IV on SPY real data."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import pandas as pd
from engine.models.crr import crr_price
from engine.models.black_scholes import bs_price
from engine.iv_solver import solve_iv
from validation.data_fetcher import fetch_options_chain

print("=" * 68)
print(" BS EUROPEAN IV vs CRR AMERICAN IV ON SPY REAL DATA")
print("=" * 68)

snap = fetch_options_chain("SPY", max_expiries=2)
S, r, q = snap.spot, snap.risk_free_rate, snap.dividend_yield
chain = snap.chain.copy()
chain["moneyness"] = chain["strike"] / S
print(f"SPY spot: {S:.2f}, r={r:.4f}, q={q:.4f}")

liquid = chain[
    (chain["volume"].fillna(0) > 0) &
    (chain["mid"] > 0.05) &
    (chain["moneyness"].between(0.92, 1.08))
].copy()
print(f"Liquid contracts: {len(liquid)}")
print("Running CRR IV solver (N=100, ~2ms/contract)...")

rows = []
for _, row in liquid.iterrows():
    K, T, mp = float(row["strike"]), float(row["T"]), float(row["mid"])
    ot = str(row["option_type"])

    bs_result = solve_iv(S_or_F=S, K=K, T=T, r=r, market_price=mp,
                         q=q, option_type=ot, model="bs")
    crr_result = solve_iv(S_or_F=S, K=K, T=T, r=r, market_price=mp,
                          q=q, option_type=ot, model="crr")

    if not (bs_result["converged"] and crr_result["converged"]):
        continue

    bs_iv, crr_iv = bs_result["iv"], crr_result["iv"]
    bs_rep = bs_price(S=S, K=K, T=T, r=r, sigma=bs_iv, q=q, option_type=ot)
    crr_rep = crr_price(S=S, K=K, T=T, r=r, sigma=crr_iv, q=q,
                        option_type=ot, N=150)

    rows.append({
        "expiry": row["expiry"], "option_type": ot,
        "strike": K, "moneyness": round(float(row["moneyness"]), 4),
        "market_mid": round(mp, 4),
        "bs_iv": round(bs_iv, 5), "crr_iv": round(crr_iv, 5),
        "iv_bias": round(bs_iv - crr_iv, 5),
        "bs_reprice_err": round(abs(bs_rep - mp), 6),
        "crr_reprice_err": round(abs(crr_rep - mp), 6),
    })

df = pd.DataFrame(rows)
print(f"Both converged: {len(df)}")

if df.empty:
    print("No contracts with both solvers converging.")
    sys.exit(0)

df["mono_bucket"] = pd.cut(df["moneyness"],
    bins=[0.92, 0.97, 1.03, 1.08],
    labels=["itm", "atm", "otm"])

print(f"\n{'Bucket':<8} {'Type':<6} {'n':>4} "
      f"{'Mean BS IV':>11} {'Mean CRR IV':>12} "
      f"{'Bias (BS-CRR)':>14} {'Max bias':>10}")
print("-" * 68)

for (bucket, ot), group in df.groupby(["mono_bucket", "option_type"],
                                       observed=True):
    if len(group) == 0:
        continue
    print(f"{str(bucket):<8} {ot:<6} {len(group):>4} "
          f"{group['bs_iv'].mean() * 100:>10.2f}% "
          f"{group['crr_iv'].mean() * 100:>11.2f}% "
          f"{group['iv_bias'].mean() * 100:>+13.3f}% "
          f"{group['iv_bias'].abs().max() * 100:>9.3f}%")

mean_bias = df["iv_bias"].mean() * 100
put_bias = df[df["option_type"] == "put"]["iv_bias"].mean() * 100
call_bias = df[df["option_type"] == "call"]["iv_bias"].mean() * 100

print(f"\nOverall mean bias:    {mean_bias:+.3f} vol pts")
print(f"Put bias:             {put_bias:+.3f} vol pts")
print(f"Call bias:            {call_bias:+.3f} vol pts")
print(f"\nReprice accuracy:")
print(f"  BS reprice mean error:  {df['bs_reprice_err'].mean():.2e}")
print(f"  CRR reprice mean error: {df['crr_reprice_err'].mean():.2e}")

print(f"\n{'='*68}")
if abs(put_bias) > 0.05:
    print(f"FINDING: BS European IV overstates SPY put IV by "
          f"~{put_bias:.2f} vol pts")
    print(f"  This is the early exercise bias absorbed into vol.")
else:
    print("FINDING: Early exercise bias < 0.05 vol pts on liquid SPY.")
    print("  European BS formula is adequate for IV extraction.")
print("=" * 68)
