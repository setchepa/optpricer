"""Diagnose BAW put failure: non-monotonicity and S* search instability."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from engine.models.baw import baw_price
from engine.models.black_scholes import bs_price, _d1_d2
from scipy.stats import norm
import numpy as np

S, K, T, r, q = 580, 580, 0.25, 0.05, 0.013

print("BAW put price monotonicity check (sigma sweep):")
print(f"{'sigma':>8} {'BS put':>10} {'BAW put':>10} {'BAW > BS':>9} {'monotone':>9}")
print("-" * 50)
prev_baw = 0.0
breaks = 0
for sigma in np.linspace(0.05, 1.50, 30):
    bs_p = bs_price(S=S, K=K, T=T, r=r, sigma=sigma, q=q, option_type="put")
    try:
        baw_p = baw_price(S=S, K=K, T=T, r=r, sigma=sigma, q=q, option_type="put")
    except Exception:
        baw_p = float("nan")
    mono = "YES" if baw_p >= prev_baw - 1e-6 else "NO <- BREAK"
    if "BREAK" in mono:
        breaks += 1
    print(f"{sigma:>8.3f} {bs_p:>10.4f} {baw_p:>10.4f} "
          f"{'YES' if baw_p > bs_p + 1e-6 else 'no':>9} {mono:>9}")
    if not np.isnan(baw_p):
        prev_baw = baw_p

print(f"\nMonotonicity breaks: {breaks}")

# S* search stability
print("\nBAW S* search stability (put, ATM SPY params):")
sigma = 0.20
M = 2 * r / sigma**2
N_param = 2 * (r - q) / sigma**2
q1_val = (-(N_param - 1) - np.sqrt((N_param - 1)**2 + 4 * M / (1 - np.exp(-r * T)))) / 2
print(f"  q1 parameter: {q1_val:.6f}")

def eq_put(S_star):
    d1s, _ = _d1_d2(S_star, K, T, r, sigma, q)
    lhs = bs_price(S_star, K, T, r, sigma, q, "put") - (K - S_star)
    rhs = -(1 - np.exp(-q * T) * norm.cdf(-d1s)) * S_star / q1_val
    return lhs - rhs

lo = max(K * np.exp(-10 * sigma * np.sqrt(T)), 1e-4)
hi = K
print(f"  eq_put at lo={lo:.2f}: {eq_put(lo):.6f}")
print(f"  eq_put at hi={hi:.2f}: {eq_put(hi):.6f}")
sign_change = (eq_put(lo) * eq_put(hi) < 0)
print(f"  Sign change (brentq will find root): {sign_change}")
if not sign_change:
    print("  <- NO SIGN CHANGE: brentq returns ValueError,")
    print("     BAW falls back to European price, creating discontinuity.")
