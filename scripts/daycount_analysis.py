#!/usr/bin/env python3
"""Test whether business-day/252 brings IV closer to Yahoo than calendar/365."""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import pandas as pd
from datetime import date
from tabulate import tabulate

from validation.data_fetcher import fetch_options_chain
from engine.iv_solver import solve_iv

print("=" * 68)
print(" DAY-COUNT CONVENTION ANALYSIS: Calendar/365 vs Business/252")
print("=" * 68)

snapshot = fetch_options_chain("SPY", max_expiries=3)
r = snapshot.risk_free_rate
S = snapshot.spot
q = snapshot.dividend_yield
chain = snapshot.chain.copy()

today = date.today()

results = []
for _, row in chain.iterrows():
    K = float(row["strike"])
    mid = float(row["mid"])
    yf_iv = float(row.get("implied_vol_yf", float("nan")))

    if mid <= 0 or np.isnan(yf_iv):
        continue

    expiry = str(row["expiry"])
    opt = str(row["option_type"])

    # Convention 1: calendar days / 365 (current)
    T_cal = float(row["T"])

    # Convention 2: business days / 252
    bdays = int(np.busday_count(today, date.fromisoformat(expiry)))
    bdays = max(bdays, 1)
    T_bus = bdays / 252.0

    r1 = solve_iv(S_or_F=S, K=K, T=T_cal, r=r, market_price=mid,
                  q=q, option_type=opt, model="bs")
    r2 = solve_iv(S_or_F=S, K=K, T=T_bus, r=r, market_price=mid,
                  q=q, option_type=opt, model="bs")

    if r1["converged"] and r2["converged"]:
        results.append({
            "expiry": expiry,
            "T_cal": round(T_cal, 4),
            "T_bus": round(T_bus, 4),
            "T_diff_pct": round((T_bus - T_cal) / T_cal * 100, 2),
            "iv_cal": round(r1["iv"], 5),
            "iv_bus": round(r2["iv"], 5),
            "iv_yf": round(yf_iv, 5),
            "diff_cal_vs_yf": round(abs(r1["iv"] - yf_iv), 5),
            "diff_bus_vs_yf": round(abs(r2["iv"] - yf_iv), 5),
            "moneyness": round(K / S, 4),
            "option_type": opt,
        })

df = pd.DataFrame(results)

df["mono_bucket"] = pd.cut(df["moneyness"],
    bins=[0, 0.92, 0.97, 1.03, 1.08, np.inf],
    labels=["deep_itm", "itm", "atm", "otm", "deep_otm"])

print(f"\nContracts compared: {len(df)}")
print(f"\nDay-count convention impact on IV agreement with Yahoo:")
print(f"{'Expiry':<14} {'n':>5} {'Calendar < 3pt':>15} "
      f"{'Business < 3pt':>15} {'Winner':>10}")
print("-" * 62)

for expiry, group in df.groupby("expiry"):
    n = len(group)
    cal = (group["diff_cal_vs_yf"] < 0.03).mean()
    bus = (group["diff_bus_vs_yf"] < 0.03).mean()
    winner = ("business" if bus > cal + 0.02 else
              "calendar" if cal > bus + 0.02 else "tie")
    print(f"{expiry:<14} {n:>5} {cal * 100:>14.1f}% "
          f"{bus * 100:>14.1f}% {winner:>10}")

cal_overall = (df["diff_cal_vs_yf"] < 0.03).mean()
bus_overall = (df["diff_bus_vs_yf"] < 0.03).mean()
print(f"\nOverall:")
print(f"  Calendar/365:  {cal_overall * 100:.1f}% within 3 vol pts of Yahoo")
print(f"  Business/252:  {bus_overall * 100:.1f}% within 3 vol pts of Yahoo")

# ATM only
atm = df[df["mono_bucket"] == "atm"]
if len(atm) > 0:
    print(f"\nATM contracts only (n={len(atm)}):")
    print(f"  Calendar/365:  {(atm['diff_cal_vs_yf'] < 0.03).mean() * 100:.1f}%")
    print(f"  Business/252:  {(atm['diff_bus_vs_yf'] < 0.03).mean() * 100:.1f}%")

    print(f"\nMean |diff| at ATM:")
    print(f"  Calendar:  {atm['diff_cal_vs_yf'].mean() * 100:.3f} vol pts")
    print(f"  Business:  {atm['diff_bus_vs_yf'].mean() * 100:.3f} vol pts")

print(f"\n{'='*68}")
print("CONCLUSION:")
if bus_overall > cal_overall + 0.05:
    print("  ADOPT business-day convention — meaningfully better agreement")
    print("  Action: add T_convention parameter to API (default: calendar)")
elif abs(bus_overall - cal_overall) < 0.02:
    print("  KEEP calendar convention — no meaningful difference")
    print("  Action: document that Yahoo uses a different convention")
else:
    print("  MIXED — marginal difference, investigate ATM specifically")
print("=" * 68)
