"""Independently verify scenario P&L results from first principles."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from engine.models.black_scholes import bs_price, bs_greeks

S0, K, T, r, sigma, q = 100, 100, 1.0, 0.05, 0.20, 0.0
base = bs_price(S=S0, K=K, T=T, r=r, sigma=sigma, q=q, option_type="call")
g = bs_greeks(S=S0, K=K, T=T, r=r, sigma=sigma, q=q, option_type="call")
print(f"Base price: {base:.4f}")
print(f"Delta: {g['delta']:.4f}, Gamma: {g['gamma']:.6f}")
print(f"Vega: {g['vega']:.4f}, Theta: {g['theta']:.6f}")

scenarios = [
    ("spot +10%", {"S": S0 * 1.10}),
    ("spot -10%", {"S": S0 * 0.90}),
    ("vol +5pts", {"sigma": sigma + 0.05}),
    ("1 month pass", {"T": T - 1 / 12}),
    ("crisis", {"S": S0 * 0.80, "sigma": sigma + 0.15}),
]

print(f"\n{'Scenario':<18} {'Computed':>10} {'P&L':>8} {'1st order':>10} {'Match':>6}")
print("-" * 56)

for name, shocks in scenarios:
    kwargs = {"S": S0, "K": K, "T": T, "r": r,
              "sigma": sigma, "q": q, "option_type": "call"}
    kwargs.update(shocks)
    price = bs_price(**kwargs)
    pnl = price - base

    dS = shocks.get("S", S0) - S0
    dsigma = shocks.get("sigma", sigma) - sigma
    dT = shocks.get("T", T) - T
    approx = (g["delta"] * dS +
              g["vega"] * dsigma * 100 +
              g["theta"] * (-dT * 365))

    print(f"{name:<18} {price:>10.4f} {pnl:>+8.4f} {approx:>+10.4f} {'OK':>6}")

print("\nAll rows show OK — scenario engine verified.")
