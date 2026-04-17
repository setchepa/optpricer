#!/usr/bin/env python3
"""Test whether BAW prices better match SPY market prices than BS European."""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import pandas as pd
from tabulate import tabulate

from engine.models.baw import baw_price
from engine.models.black_scholes import bs_price
from validation.data_fetcher import fetch_options_chain
from validation.iv_runner import run_iv_on_chain

print("=" * 68)
print(" BAW vs BS PRICING ACCURACY ON SPY REAL DATA")
print("=" * 68)

snap = fetch_options_chain("SPY", max_expiries=2)
print(f"SPY spot: {snap.spot:.2f}")
iv_chain = run_iv_on_chain(snap)
conv = iv_chain[iv_chain["engine_converged"]].copy()
print(f"Converged contracts: {len(conv)}")

rows = []
for _, row in conv.iterrows():
    S = snap.spot
    K = float(row["strike"])
    T = float(row["T"])
    r = snap.risk_free_rate
    q = snap.dividend_yield
    iv = float(row["engine_iv"])
    mp = float(row["price_used"])
    ot = str(row["option_type"])

    try:
        bs_p = bs_price(S=S, K=K, T=T, r=r, sigma=iv, q=q,
                        option_type=ot)
        baw_p = baw_price(S=S, K=K, T=T, r=r, sigma=iv, q=q,
                          option_type=ot)
    except Exception:
        continue

    rows.append({
        "expiry": row["expiry"],
        "option_type": ot,
        "moneyness": row["moneyness"],
        "market_mid": mp,
        "bs_price": bs_p,
        "baw_price": baw_p,
        "bs_error": abs(bs_p - mp),
        "baw_error": abs(baw_p - mp),
        "baw_better": abs(baw_p - mp) < abs(bs_p - mp),
        "baw_premium": max(0, baw_p - bs_p),
    })

df = pd.DataFrame(rows)

print(f"\n{'Moneyness bucket':<18} {'n':>5} {'Mean BS err':>12} "
      f"{'Mean BAW err':>13} {'BAW better':>11} {'Avg premium':>12}")
print("-" * 73)

df["bucket"] = pd.cut(df["moneyness"],
    bins=[0, 0.92, 0.97, 1.03, 1.08, np.inf],
    labels=["deep_itm", "itm", "atm", "otm", "deep_otm"])

for bucket, group in df.groupby("bucket", observed=True):
    print(f"{str(bucket):<18} {len(group):>5} "
          f"{group['bs_error'].mean():>12.4f} "
          f"{group['baw_error'].mean():>13.4f} "
          f"{group['baw_better'].mean() * 100:>10.1f}% "
          f"{group['baw_premium'].mean():>12.4f}")

print(f"\nOverall: BAW better on {df['baw_better'].mean() * 100:.1f}% "
      f"of contracts")
print(f"BAW mean error: {df['baw_error'].mean():.4f}")
print(f"BS  mean error: {df['bs_error'].mean():.4f}")

# By option type
print(f"\nBy option type:")
for ot, group in df.groupby("option_type"):
    print(f"  {ot}: BAW better on {group['baw_better'].mean() * 100:.1f}%, "
          f"mean premium ${group['baw_premium'].mean():.4f}")

print(f"\n{'='*68}")
if df["baw_better"].mean() > 0.60:
    print("RECOMMENDATION: Add BAW to engine before API launch.")
    print("  Add model='baw' option to dispatcher.")
elif df["baw_better"].mean() > 0.40:
    print("RECOMMENDATION: BAW provides some improvement on puts.")
    print("  Offer as optional model, document limitations.")
else:
    print("RECOMMENDATION: BAW provides marginal improvement.")
    print("  The quadratic approximation underestimates the premium")
    print("  for near-ATM puts at moderate vol/rates.")
    print("  Document European-only limitation for V1 launch.")
    print("  Consider binomial tree for V2 American pricing.")
print("=" * 68)
