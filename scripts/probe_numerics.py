"""Numerical stability probe — diagnostic script (not a test).

Sweeps parameters to find NaN, inf, negative prices, and IV solver breakdown.
"""

import sys
import os
import math
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from engine.models.black_scholes import bs_price, bs_greeks
from engine.models.bachelier import bachelier_price
from engine.iv_solver import solve_iv


def probe_vol_smile():
    """Sweep sigma from 0.001 to 5.0, check for bad outputs."""
    print("=" * 70)
    print("1. VOL SMILE RANGE (sigma from 0.001 to 5.0)")
    print("=" * 70)
    issues = 0
    for sigma in np.linspace(0.001, 5.0, 100):
        price = bs_price(100, 100, 1.0, 0.05, sigma)
        if not math.isfinite(price):
            print(f"  NaN/inf at sigma={sigma:.4f}: price={price}")
            issues += 1
        elif price < 0:
            print(f"  NEGATIVE price at sigma={sigma:.4f}: price={price}")
            issues += 1
        elif price > 100:
            print(f"  Price > S at sigma={sigma:.4f}: price={price:.4f}")
            issues += 1
    print(f"  Issues found: {issues}")
    return issues


def probe_strike_sweep():
    """Sweep K from 1 to 500, check delta bounds."""
    print("\n" + "=" * 70)
    print("2. STRIKE SWEEP (K from 1 to 500)")
    print("=" * 70)
    issues = 0
    for K in np.linspace(1, 500, 100):
        g = bs_greeks(100, K, 1.0, 0.05, 0.20)
        if not (0 <= g["delta"] <= 1):
            print(f"  Call delta out of [0,1] at K={K:.1f}: delta={g['delta']}")
            issues += 1
        g_put = bs_greeks(100, K, 1.0, 0.05, 0.20, option_type="put")
        if not (-1 <= g_put["delta"] <= 0):
            print(f"  Put delta out of [-1,0] at K={K:.1f}: delta={g_put['delta']}")
            issues += 1
    print(f"  Issues found: {issues}")
    return issues


def probe_time_sweep():
    """Sweep T from 1/365 to 10.0, check all greeks for NaN/inf."""
    print("\n" + "=" * 70)
    print("3. TIME SWEEP (T from 1/365 to 10.0)")
    print("=" * 70)
    issues = 0
    for T in np.linspace(1 / 365, 10.0, 50):
        g = bs_greeks(100, 100, T, 0.05, 0.20, second_order=True)
        for key, val in g.items():
            if isinstance(val, (int, float)) and not math.isfinite(val):
                print(f"  NaN/inf at T={T:.4f}: {key}={val}")
                issues += 1
    print(f"  Issues found: {issues}")
    return issues


def probe_iv_stress():
    """Sweep true sigma, recover via IV solver."""
    print("\n" + "=" * 70)
    print("4. IV SOLVER STRESS (sigma from 0.01 to 4.0)")
    print("=" * 70)
    sigmas = np.linspace(0.01, 4.0, 50)
    breakdown = None
    print(f"  {'sigma_true':>10}  {'recovered':>10}  {'error':>10}  {'method':>8}  {'conv':>5}")
    print(f"  {'-'*10}  {'-'*10}  {'-'*10}  {'-'*8}  {'-'*5}")
    for sigma in sigmas:
        price = bs_price(100, 100, 1.0, 0.05, sigma)
        result = solve_iv(100, 100, 1.0, 0.05, price, model="bs")
        if result["converged"]:
            err = abs(result["iv"] - sigma)
            status = "OK" if err < 1e-4 else "DRIFT"
        else:
            err = float("nan")
            status = "FAIL"
            if breakdown is None:
                breakdown = sigma
        print(f"  {sigma:10.4f}  {result['iv'] or 'None':>10}  {err:10.2e}  "
              f"{result['method'] or 'None':>8}  {status}")

    if breakdown:
        print(f"\n  BREAKDOWN POINT: sigma={breakdown:.4f}")
    else:
        print(f"\n  No breakdown — solver is stable across full range")
    return breakdown


def probe_cross_model():
    """Compare BS vs Bachelier for small vol (should converge)."""
    print("\n" + "=" * 70)
    print("5. CROSS-MODEL CONSISTENCY (BS vs Bachelier, small vol)")
    print("=" * 70)
    F = 100
    for sigma in [0.01, 0.05, 0.10, 0.20]:
        sigma_n = F * sigma  # first-order normal vol approximation
        bs_p = bs_price(F, 100, 1.0, 0.0, sigma, 0.0, "call")
        bach_p = bachelier_price(F, 100, 1.0, 0.0, sigma_n, "call")
        diff = abs(bs_p - bach_p)
        print(f"  sigma={sigma:.2f}  sigma_n={sigma_n:.1f}  "
              f"BS={bs_p:.6f}  Bach={bach_p:.6f}  diff={diff:.6f}")


if __name__ == "__main__":
    total = 0
    total += probe_vol_smile()
    total += probe_strike_sweep()
    total += probe_time_sweep()
    breakdown = probe_iv_stress()
    probe_cross_model()

    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    print(f"  Total NaN/inf/bound issues: {total}")
    print(f"  IV solver breakdown sigma:  {breakdown or 'None (stable)'}")
    if total == 0 and breakdown is None:
        print("  ALL PROBES CLEAN")
    else:
        print("  ISSUES DETECTED — review output above")
