#!/usr/bin/env python3
"""Fit SVI surface to real SPY options data and report quality."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from validation.data_fetcher import fetch_options_chain
from validation.iv_runner import run_iv_on_chain
from engine.analytics.surface import (build_surface, OptionQuote,
                                       check_svi_butterfly_arbitrage)

print("Fetching SPY options chain...")
snap = fetch_options_chain("SPY", max_expiries=3)
iv_chain = run_iv_on_chain(snap)

liquid = iv_chain[
    iv_chain["engine_converged"] &
    (iv_chain["volume"].fillna(0) > 0) &
    (iv_chain["moneyness"].between(0.80, 1.20))
]

quotes = [
    OptionQuote(K=float(r["strike"]), T=float(r["T"]),
                market_price=float(r["price_used"]),
                option_type=str(r["option_type"]))
    for _, r in liquid.iterrows()
]

print(f"Quotes for SVI fitting: {len(quotes)}")
surface = build_surface(quotes=quotes, S=snap.spot,
                        r=snap.risk_free_rate, q=snap.dividend_yield,
                        model="svi", iv_model="bs")

print(f"\nSVI Fit Quality — SPY Real Data:")
print(f"{'Expiry':<10} {'T':>6} {'n_pts':>6} {'RMSE (pts)':>11} "
      f"{'SVI fit':>8} {'bfly_arb':>9} {'ATM IV':>8}")
print("-" * 62)

for sl in surface.slices:
    bfly = "YES" if sl.butterfly_arb else "no"
    fit = "svi" if sl.svi_params else "raw"
    print(f"T={sl.T:<7.3f} {sl.T:>6.3f} {len(sl.strikes):>6} "
          f"{sl.fit_error * 100:>10.3f}% "
          f"{fit:>8} {bfly:>9} {sl.atm_iv * 100:>7.2f}%")

print(f"\nCalendar arb free: {surface.calendar_arb}")
print(f"Any butterfly arb: {surface.any_butterfly_arb}")

from engine.analytics.surface import interpolate_vol
print(f"\nInterpolation at non-input points:")
if len(surface.slices) >= 2:
    T_mid = (surface.slices[0].T + surface.slices[1].T) / 2
    for K_factor in [0.95, 1.00, 1.05]:
        K = snap.spot * K_factor
        iv = interpolate_vol(surface, K=K, T=T_mid)
        if iv:
            print(f"  K={K:.1f}, T={T_mid:.3f}: IV={iv * 100:.2f}%")
