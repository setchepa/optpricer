"""Diagnose the B76 ATM benchmark discrepancy."""

import sys
import os
import numpy as np
from scipy.stats import norm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from engine.models.black76 import b76_price
from engine.models.black_scholes import bs_price

print("=" * 70)
print("B76 ATM BENCHMARK DIAGNOSIS")
print("F=100, K=100, T=1.0, r=0.05, sigma=0.20")
print("=" * 70)

# 1. Implementation result
impl_price = b76_price(100, 100, 1.0, 0.05, 0.20, "call")
print(f"\n1. b76_price(F=100, K=100, T=1, r=0.05, sigma=0.20) = {impl_price:.10f}")

# 2. BS-to-B76 equivalence: set q=r so carry cancels
bs_equiv = bs_price(100, 100, 1.0, 0.05, 0.20, q=0.05, option_type="call")
print(f"2. bs_price(S=100, K=100, T=1, r=0.05, sigma=0.20, q=0.05) = {bs_equiv:.10f}")
print(f"   Difference (B76 vs BS with q=r): {abs(impl_price - bs_equiv):.2e}")

# 3. Manual step-by-step calculation
print("\n3. Manual calculation (r=0.05):")
F, K, T, r, sigma = 100, 100, 1.0, 0.05, 0.20
d1 = (np.log(F/K) + 0.5 * sigma**2 * T) / (sigma * np.sqrt(T))
d2 = d1 - sigma * np.sqrt(T)
print(f"   ln(F/K) = ln(1) = {np.log(F/K):.10f}")
print(f"   0.5 * sigma^2 * T = 0.5 * {sigma**2} * {T} = {0.5 * sigma**2 * T:.10f}")
print(f"   sigma * sqrt(T) = {sigma * np.sqrt(T):.10f}")
print(f"   d1 = {d1:.10f}")
print(f"   d2 = {d2:.10f}")
print(f"   N(d1) = {norm.cdf(d1):.10f}")
print(f"   N(d2) = {norm.cdf(d2):.10f}")
print(f"   N(-d2) = {norm.cdf(-d2):.10f}")
print(f"   exp(-r*T) = {np.exp(-r*T):.10f}")

call_manual = np.exp(-r*T) * (F * norm.cdf(d1) - K * norm.cdf(d2))
print(f"   Call = exp(-rT) * [F*N(d1) - K*N(d2)]")
print(f"        = {np.exp(-r*T):.6f} * [{F}*{norm.cdf(d1):.6f} - {K}*{norm.cdf(d2):.6f}]")
print(f"        = {np.exp(-r*T):.6f} * [{F*norm.cdf(d1):.6f} - {K*norm.cdf(d2):.6f}]")
print(f"        = {np.exp(-r*T):.6f} * {F*norm.cdf(d1) - K*norm.cdf(d2):.6f}")
print(f"        = {call_manual:.10f}")

# 4. The r=0 case
print("\n4. Manual calculation (r=0):")
call_r0 = np.exp(0) * (F * norm.cdf(d1) - K * norm.cdf(d2))
# Note: d1 and d2 are the same because they don't depend on r in B76
print(f"   d1, d2 are unchanged (no r in d1/d2 for B76)")
print(f"   Call(r=0) = 1.0 * [{F*norm.cdf(d1):.6f} - {K*norm.cdf(d2):.6f}]")
print(f"            = {call_r0:.10f}")

# Also compute using the implementation with r=0
impl_r0 = b76_price(100, 100, 1.0, 0.0, 0.20, "call")
print(f"   b76_price(r=0) = {impl_r0:.10f}")

print("\n" + "=" * 70)
print("DIAGNOSIS:")
print("=" * 70)

expected_benchmark = 7.9656
print(f"\n  Original benchmark expected:        {expected_benchmark}")
print(f"  Implementation (r=0.05):            {impl_price:.4f}")
print(f"  Implementation (r=0.00):            {impl_r0:.4f}")
print(f"  Manual calculation (r=0.05):        {call_manual:.4f}")
print(f"  Manual calculation (r=0.00):        {call_r0:.4f}")
print(f"  BS with q=r=0.05 (equivalence):     {bs_equiv:.4f}")

if abs(impl_price - call_manual) < 1e-8:
    print(f"\n  Implementation matches manual calc: YES")
else:
    print(f"\n  Implementation matches manual calc: NO — BUG DETECTED")
    print(f"  Difference: {abs(impl_price - call_manual):.2e}")

if abs(call_r0 - expected_benchmark) < 0.001:
    print(f"  Benchmark 7.9656 matches r=0 case:  YES")
    print(f"\n  VERDICT: B76 implementation is CORRECT.")
    print(f"  The benchmark value 7.9656 was computed with r=0, not r=0.05.")
    print(f"  The correct price with r=0.05 is {impl_price:.4f}.")
else:
    print(f"  Benchmark 7.9656 matches r=0 case:  NO")
    print(f"\n  VERDICT: Further investigation needed.")

if abs(impl_price - bs_equiv) < 1e-8:
    print(f"\n  Cross-check: B76 matches BS(q=r):   PASS")
else:
    print(f"\n  Cross-check: B76 matches BS(q=r):   FAIL — possible BUG")
