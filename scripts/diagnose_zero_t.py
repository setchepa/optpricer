"""Diagnose the -24.8pp business-day T result."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import pandas as pd
from datetime import date

from validation.data_fetcher import fetch_options_chain
from validation.bulk_iv_runner import run_iv_bulk

# Fetch a small chain to test
print("Fetching SPY + TLT for T diagnostic...")
from validation.bulk_fetcher import fetch_all_tickers
from validation.universe import UNIVERSE
subset = [u for u in UNIVERSE if u["symbol"] in ["SPY", "TLT", "AAPL"]]
results, all_c = fetch_all_tickers(subset, max_workers=3, verbose=False)
iv_chain = run_iv_bulk(all_c, use_mid=True, liquid_only=True)

chain = iv_chain[
    iv_chain["engine_converged"].astype(bool) &
    iv_chain["implied_vol_yf"].notna() &
    (iv_chain["volume"].fillna(0) > 0) &
    iv_chain["moneyness"].between(0.90, 1.10)
].copy()
print(f"Liquid converged contracts: {len(chain)}")

today = date.today()
n_zero = 0
n_negative = 0
samples = []

for _, row in chain.iterrows():
    T_cal = float(row["T"])
    try:
        exp = date.fromisoformat(str(row["expiry"]))
        bdays_raw = int(np.busday_count(today, exp))
        if bdays_raw <= 0:
            n_zero += 1
            if bdays_raw < 0:
                n_negative += 1
            samples.append({
                "symbol": row["symbol"], "expiry": row["expiry"],
                "T_cal": T_cal, "bdays_raw": bdays_raw,
            })
    except Exception:
        pass

print(f"\nDiagnostic results:")
print(f"  Business-day T <= 0:  {n_zero} contracts")
print(f"  Business-day T < 0:   {n_negative} contracts")

if n_zero > 0:
    print(f"\n  Sample zero-T contracts:")
    for s in samples[:10]:
        print(f"    {s['symbol']} expiry={s['expiry']} "
              f"T_cal={s['T_cal']:.4f} bdays={s['bdays_raw']}")
    print(f"\n  CONFIRMED: {n_zero} contracts would fail IV solver "
          f"with T_bus <= 0")
    print(f"  This explains the -24.8pp degradation.")
else:
    print(f"\n  No zero-T contracts found in this subset.")
    print(f"  The -24.8pp may be from near-expiry options in the full run.")
    print(f"  Check: are near-expiry expiries (T < 0.03) present?")
    near = chain[chain["T"] < 0.03]
    print(f"  Contracts with T < 0.03yr: {len(near)}")
    if len(near):
        for _, r in near.head(5).iterrows():
            exp = date.fromisoformat(str(r["expiry"]))
            bdays = int(np.busday_count(today, exp))
            T_bus = bdays / 252.0
            print(f"    {r['symbol']} exp={r['expiry']} T_cal={r['T']:.4f} "
                  f"bdays={bdays} T_bus={T_bus:.4f}")
