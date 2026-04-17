#!/usr/bin/env python3
"""Load test: simulates sustained Ultra tier throughput."""
import sys, time, statistics
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from fastapi.testclient import TestClient
from api.main import app
from engine.models.black_scholes import bs_price

client = TestClient(app, raise_server_exceptions=False)
HEADERS = {"X-API-Tier": "ultra"}

ATM = {"model": "bs", "S": 100, "K": 100, "T": 1.0,
       "r": 0.05, "sigma": 0.20, "q": 0.0, "option_type": "call"}


def bench(path, body, n=200):
    times = []
    for _ in range(n):
        t0 = time.perf_counter()
        r = client.post(path, json=body, headers=HEADERS)
        times.append(time.perf_counter() - t0)
        assert r.status_code == 200, f"{path} returned {r.status_code}"
    s = sorted(times)
    return {"mean_ms": round(statistics.mean(times) * 1e3, 2),
            "p99_ms": round(s[int(0.99 * n)] * 1e3, 2),
            "max_rps": round(1 / statistics.mean(times))}


print("Load test — Ultra tier (10 rps target)")
print("=" * 60)

results = {}
results["POST /price (bs)"] = bench("/price", ATM)
results["POST /greeks"] = bench("/greeks", ATM)

price = bs_price(S=100, K=100, T=1.0, r=0.05, sigma=0.20)
results["POST /iv (bs)"] = bench("/iv", {
    "model": "bs", "S": 100, "K": 100, "T": 1.0, "r": 0.05,
    "q": 0.0, "market_price": price, "option_type": "call"})

results["POST /scenario"] = bench("/scenario", {
    "S": 100, "K": 100, "T": 1.0, "r": 0.05, "sigma": 0.20,
    "q": 0.0, "option_type": "call", "model": "bs",
    "shocks": [{"dS_pct": 0.10, "label": "up10"}]}, n=100)

results["POST /strategy"] = bench("/strategy", {
    "S": 100, "r": 0.05, "q": 0.0, "model": "bs",
    "legs": [{"K": 100, "T": 1.0, "option_type": "call",
              "position": 1, "sigma": 0.20},
             {"K": 100, "T": 1.0, "option_type": "put",
              "position": 1, "sigma": 0.20}]}, n=100)

print(f"\n{'Endpoint':<28} {'mean ms':>8} {'p99 ms':>8} "
      f"{'max rps':>8} {'Status':>8}")
print("-" * 65)

all_pass = True
for name, r in results.items():
    ok = r["max_rps"] >= 10 and r["p99_ms"] <= 100
    status = "PASS" if ok else "WARN"
    if not ok:
        all_pass = False
    print(f"{name:<28} {r['mean_ms']:>8.2f} {r['p99_ms']:>8.2f} "
          f"{r['max_rps']:>8} {status:>8}")

print()
if all_pass:
    print("All endpoints meet Ultra tier targets (10 rps, p99 < 100ms).")
else:
    print("Some endpoints below target.")
