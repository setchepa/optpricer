"""Verify discrete dividend override for monthly-distribution ETFs."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import yfinance as yf
import numpy as np
import pandas as pd
from datetime import date, datetime
from validation.data_fetcher import fetch_risk_free_rate
from engine.iv_solver_vectorized import solve_iv_batch_vec

MONTHLY_ETFS = ["TLT", "HYG", "LQD", "IEF", "AGG"]
r_rate = fetch_risk_free_rate()

print("Dividend override diagnostic")
print("=" * 60)
print(f"{'Ticker':<6} {'Standard q':>12} {'Override q':>12} "
      f"{'Diff (pp)':>10} {'Source'}")
print("-" * 60)

override_results = {}
for symbol in MONTHLY_ETFS:
    t = yf.Ticker(symbol)
    spot = float(t.fast_info.last_price)

    try:
        div_pct = float(t.info.get("trailingAnnualDividendYield", 0.0) or 0.0)
        q_standard = np.log(1 + div_pct) if 0 < div_pct < 0.15 else 0.0
    except Exception:
        q_standard = 0.0

    q_override = q_standard
    source = "standard (fallback)"
    try:
        divs = t.dividends
        if not divs.empty and len(divs) >= 2:
            recent = divs.iloc[-3:].values
            monthly_avg = float(recent.mean())
            annual = 12 * monthly_avg / spot
            q_cand = float(np.log(1 + annual))
            if 0 < q_cand < 0.20:
                q_override = q_cand
                source = f"monthly*12 (avg ${monthly_avg:.4f}/mo)"
    except Exception as e:
        source = f"failed: {e}"

    diff = (q_override - q_standard) * 100
    print(f"{symbol:<6} {q_standard * 100:>11.4f}% {q_override * 100:>11.4f}% "
          f"{diff:>+9.4f}% {source}")
    override_results[symbol] = {"spot": spot, "q_standard": q_standard,
                                "q_override": q_override}

# TLT IV agreement test
print(f"\n{'=' * 60}")
print("IV agreement test: TLT standard q vs override q")
print(f"{'=' * 60}")

tlt = yf.Ticker("TLT")
spot = override_results["TLT"]["spot"]
q_std = override_results["TLT"]["q_standard"]
q_ovr = override_results["TLT"]["q_override"]
today = date.today()

rows = []
for expiry in tlt.options[:3]:
    exp_date = datetime.strptime(expiry, "%Y-%m-%d").date()
    T = max((exp_date - today).days / 365.0, 1e-6)
    if T < 0.02:
        continue
    try:
        chain = tlt.option_chain(expiry)
        for ot, df in [("call", chain.calls), ("put", chain.puts)]:
            df = df.copy()
            df["expiry"] = expiry
            df["option_type"] = ot
            df["T"] = T
            df["mid"] = (df["bid"] + df["ask"]) / 2
            df["implied_vol_yf"] = df.get("impliedVolatility", np.nan)
            df["moneyness"] = df["strike"] / spot
            df = df[(df["mid"] > 0) & (df["volume"].fillna(0) > 0) &
                    df["moneyness"].between(0.90, 1.10) &
                    df["implied_vol_yf"].notna()]
            rows.append(df)
    except Exception:
        continue

if not rows:
    print("  Could not fetch TLT chain.")
else:
    tlt_chain = pd.concat(rows, ignore_index=True)
    print(f"  TLT liquid near-ATM contracts: {len(tlt_chain)}")

    def test_q(chain_df, q_val, label):
        contracts = [
            {"S_or_F": spot, "K": float(row["strike"]), "T": float(row["T"]),
             "r": r_rate, "q": q_val, "market_price": float(row["mid"]),
             "option_type": str(row["option_type"]), "model": "bs"}
            for _, row in chain_df.iterrows()
        ]
        results = solve_iv_batch_vec(contracts)
        pairs = [(res["iv"], float(row["implied_vol_yf"]))
                 for res, (_, row) in zip(results, chain_df.iterrows())
                 if res["converged"] and res["iv"] and not np.isnan(row["implied_vol_yf"])]
        if not pairs:
            return None
        diffs = [abs(iv - yf) for iv, yf in pairs]
        pct = sum(1 for d in diffs if d < 0.03) / len(diffs)
        mean_d = np.mean(diffs)
        print(f"  {label}:")
        print(f"    q = {q_val * 100:.4f}%")
        print(f"    Within 3pt: {pct * 100:.1f}%  Mean diff: {mean_d * 100:.3f} pts  N={len(diffs)}")
        return pct

    pct_std = test_q(tlt_chain, q_std, "Standard q")
    pct_ovr = test_q(tlt_chain, q_ovr, "Override q")

    if pct_std is not None and pct_ovr is not None:
        impact = (pct_ovr - pct_std) * 100
        print(f"\n  Override impact: {impact:+.1f}pp")
        if impact > 3:
            print(f"  CASE A: Override meaningfully improves TLT.")
        elif impact < -3:
            print(f"  CASE C: Override makes agreement WORSE.")
        else:
            print(f"  CASE B: Override has < 3pp impact (neutral).")

# Ex-dividend timing
print(f"\n{'=' * 60}")
print("Ex-dividend timing analysis")
print(f"{'=' * 60}")

for symbol in ["TLT", "HYG"]:
    t = yf.Ticker(symbol)
    s = override_results[symbol]["spot"]
    try:
        divs = t.dividends
        if divs.empty:
            print(f"  {symbol}: no dividend history")
            continue
        from dateutil.relativedelta import relativedelta
        last_ex = divs.index[-1].date()
        next_ex = last_ex + relativedelta(months=1)
        days = (next_ex - today).days
        last_amt = float(divs.iloc[-1])
        print(f"  {symbol}: last ex-div={last_ex}, est next={next_ex} "
              f"({days} days)")
        print(f"    Last div: ${last_amt:.4f} ({last_amt / s * 100:.3f}% of spot)")
    except Exception as e:
        print(f"  {symbol}: error - {e}")
