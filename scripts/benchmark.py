"""Performance baseline for the options pricing engine.

Measures per-call latency and batch throughput for the dispatcher's
price / greeks / implied_vol entry points.
"""

import sys
import os
import time
import statistics

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from engine.models.black_scholes import bs_price, bs_price_safe, bs_greeks
from engine.models.black76 import b76_price
from engine.iv_solver import solve_iv, solve_iv_batch
from engine import dispatcher


def bench(fn, *args, n=10_000, **kwargs):
    """Run fn n times and return timing stats."""
    # Warm up
    for _ in range(100):
        fn(*args, **kwargs)

    times = []
    for _ in range(n):
        t0 = time.perf_counter()
        fn(*args, **kwargs)
        times.append(time.perf_counter() - t0)
    return {
        "mean_us": round(statistics.mean(times) * 1e6, 2),
        "p50_us": round(statistics.median(times) * 1e6, 2),
        "p99_us": round(sorted(times)[int(0.99 * n)] * 1e6, 2),
        "throughput_per_sec": round(1 / statistics.mean(times)),
    }


# Precompute prices for IV benchmarks
atm_price = bs_price(100, 100, 1.0, 0.05, 0.20)
otm_price = bs_price(100, 150, 0.01, 0.05, 0.20, 0.0, "put")


def bench_bs_price_safe():
    return bs_price_safe(100, 100, 1.0, 0.05, 0.20, 0.0, "call")


def bench_bs_greeks_first():
    return bs_greeks(100, 100, 1.0, 0.05, 0.20, 0.0, "call")


def bench_bs_greeks_second():
    return bs_greeks(100, 100, 1.0, 0.05, 0.20, 0.0, "call", second_order=True)


def bench_iv_newton():
    return solve_iv(100, 100, 1.0, 0.05, atm_price, 0.0, "call", "bs")


def bench_iv_brent():
    return solve_iv(100, 150, 0.01, 0.05, otm_price, 0.0, "put", "bs")


def bench_batch_100():
    contracts = [
        {"S_or_F": 100, "K": 90 + i * 0.4, "T": 1.0, "r": 0.05,
         "market_price": bs_price(100, 90 + i * 0.4, 1.0, 0.05, 0.25),
         "option_type": "call", "model": "bs"}
        for i in range(100)
    ]
    return solve_iv_batch(contracts)


def bench_batch_500():
    contracts = [
        {"S_or_F": 100, "K": 80 + i * 0.08, "T": 1.0, "r": 0.05,
         "market_price": bs_price(100, 80 + i * 0.08, 1.0, 0.05, 0.25),
         "option_type": "call", "model": "bs"}
        for i in range(500)
    ]
    return solve_iv_batch(contracts)


def bench_dispatcher():
    return dispatcher.price({
        "model": "bs", "S": 100, "K": 100, "T": 1.0,
        "r": 0.05, "sigma": 0.20, "option_type": "call"
    })


# Vectorized batch benchmarks
from engine.iv_solver_vectorized import solve_iv_batch_vec

_vec_contracts_100 = [
    {"S_or_F": 100, "K": 90 + i * 0.4, "T": 1.0, "r": 0.05, "q": 0.0,
     "market_price": bs_price(100, 90 + i * 0.4, 1.0, 0.05, 0.25),
     "option_type": "call", "model": "bs"}
    for i in range(100)
]
_vec_contracts_500 = [
    {"S_or_F": 100, "K": 80 + i * 0.08, "T": 1.0, "r": 0.05, "q": 0.0,
     "market_price": bs_price(100, 80 + i * 0.08, 1.0, 0.05, 0.25),
     "option_type": "call", "model": "bs"}
    for i in range(500)
]

def bench_batch_vec_100():
    return solve_iv_batch_vec(_vec_contracts_100)

def bench_batch_vec_500():
    return solve_iv_batch_vec(_vec_contracts_500)


BENCHMARKS = [
    ("bs_price_safe", bench_bs_price_safe, 200),
    ("bs_greeks (1st order)", bench_bs_greeks_first, 300),
    ("bs_greeks (2nd order)", bench_bs_greeks_second, 400),
    ("solve_iv (Newton, ATM)", bench_iv_newton, 500),
    ("solve_iv (Brent, OTM)", bench_iv_brent, 2000),
    ("solve_iv_batch(100)", bench_batch_100, 50_000),
    ("solve_iv_batch(500)", bench_batch_500, 250_000),
    ("batch_vec(100)", bench_batch_vec_100, 10_000),
    ("batch_vec(500)", bench_batch_vec_500, 50_000),
    ("dispatcher.price", bench_dispatcher, 500),
]


if __name__ == "__main__":
    print("=" * 80)
    print("PERFORMANCE BASELINE")
    print("=" * 80)
    print(f"{'Operation':<30} | {'mean µs':>8} | {'p50 µs':>8} | "
          f"{'p99 µs':>8} | {'calls/sec':>10} | {'target':>8} | {'status':>6}")
    print("-" * 30 + "-+-" + "-" * 8 + "-+-" + "-" * 8 + "-+-" +
          "-" * 8 + "-+-" + "-" * 10 + "-+-" + "-" * 8 + "-+-" + "-" * 6)

    warnings = []
    for name, fn, target_p99 in BENCHMARKS:
        n = 100 if "batch" in name else 10_000
        r = bench(fn, n=n)
        status = "PASS" if r["p99_us"] < target_p99 else "WARN"
        print(f"{name:<30} | {r['mean_us']:>8.1f} | {r['p50_us']:>8.1f} | "
              f"{r['p99_us']:>8.1f} | {r['throughput_per_sec']:>10,} | "
              f"{target_p99:>8} | {status:>6}")
        if status == "WARN":
            warnings.append(
                f"WARNING: {name} p99={r['p99_us']:.0f}µs exceeds "
                f"{target_p99}µs target"
            )

    print()
    if warnings:
        for w in warnings:
            print(f"  {w}")
    else:
        print("  All operations within target latency.")

    # CRR benchmarks
    from engine.models.crr import crr_price
    from engine.iv_solver import solve_iv as _solve_iv, solve_iv_batch

    print("\n-- CRR BENCHMARKS " + "-" * 50)

    def bench_single(fn, n_runs=500, **kwargs):
        times_ = []
        for _ in range(n_runs):
            t0_ = time.perf_counter()
            fn(**kwargs)
            times_.append(time.perf_counter() - t0_)
        s_ = sorted(times_)
        return {"mean_ms": round(statistics.mean(times_) * 1e3, 3),
                "p50_ms": round(s_[n_runs // 2] * 1e3, 3),
                "p99_ms": round(s_[int(0.99 * n_runs)] * 1e3, 3)}

    b1 = bench_single(crr_price, n_runs=500,
                       S=100, K=100, T=1.0, r=0.05,
                       sigma=0.20, q=0.02, option_type="put", N=150)
    print(f"crr_price (N=150):         "
          f"mean={b1['mean_ms']:.2f}ms  p99={b1['p99_ms']:.2f}ms")

    crr_p = crr_price(S=100, K=100, T=1.0, r=0.05,
                       sigma=0.20, q=0.02, option_type="put", N=150)
    b2 = bench_single(_solve_iv, n_runs=100,
                       S_or_F=100, K=100, T=1.0, r=0.05,
                       market_price=crr_p, q=0.02,
                       option_type="put", model="crr")
    print(f"solve_iv (crr, N=150):     "
          f"mean={b2['mean_ms']:.2f}ms  p99={b2['p99_ms']:.2f}ms")

    import numpy as np
    rng = np.random.default_rng(42)
    contracts_100 = [
        {"S_or_F": 100, "K": float(rng.uniform(85, 115)),
         "T": 1.0, "r": 0.05, "q": 0.02,
         "market_price": crr_price(100, float(rng.uniform(85, 115)),
                                    1.0, 0.05, 0.20, 0.02, "put", N=50),
         "option_type": "put", "model": "crr"}
        for _ in range(100)
    ]
    t0_ = time.perf_counter()
    r100 = solve_iv_batch(contracts_100)
    t_100 = (time.perf_counter() - t0_) * 1000
    c100 = sum(1 for r_ in r100 if r_["converged"])
    print(f"solve_iv_batch (crr, n=100): {t_100:.0f}ms  "
          f"({c100}/100 converged)")

    contracts_500 = contracts_100 * 5
    t0_ = time.perf_counter()
    r500 = solve_iv_batch(contracts_500)
    t_500 = (time.perf_counter() - t0_) * 1000
    c500 = sum(1 for r_ in r500 if r_["converged"])
    print(f"solve_iv_batch (crr, n=500): {t_500:.0f}ms  "
          f"({c500}/500 converged)")

    print()
    if b2["p99_ms"] < 50:
        print("PASS: single CRR IV solve < 50ms")
    else:
        print(f"WARN: single CRR IV solve p99={b2['p99_ms']:.1f}ms")
    if t_500 < 5000:
        print("PASS: CRR batch(500) < 5s")
    else:
        print(f"WARN: CRR batch(500) = {t_500:.0f}ms")

    # Analytics benchmarks
    from engine.analytics.surface import build_surface, OptionQuote
    from engine.analytics.strategy import build_named_strategy
    from engine.analytics.scenario import standard_risk_report
    from engine.models.black_scholes import bs_price as _bs_price

    print("\n-- ANALYTICS BENCHMARKS " + "-" * 44)

    _quotes = [
        OptionQuote(K=K, T=T,
                    market_price=_bs_price(100, K, T, 0.05, 0.20),
                    option_type="call" if K >= 100 else "put")
        for T in [0.25, 0.5, 1.0, 2.0]
        for K in [80, 85, 90, 95, 100, 105, 110, 115, 120]
    ]

    b_srf = bench_single(build_surface, n_runs=20,
                          quotes=_quotes, S=100, r=0.05, q=0.0,
                          model="svi", iv_model="bs")
    b_str = bench_single(build_named_strategy, n_runs=200,
                          name="iron_condor", S=100, K=100, T=1.0,
                          sigma=0.20, r=0.05, q=0.0)
    b_scn = bench_single(standard_risk_report, n_runs=200,
                          S=100, K=100, T=1.0, r=0.05, sigma=0.20,
                          q=0.0, option_type="call", model="bs")

    print(f"{'Operation':<40} {'mean ms':>8} {'p99 ms':>8} {'Target':>10}")
    print("-" * 70)
    rows_ = [
        ("build_surface (36 quotes, SVI)", b_srf, 500),
        ("iron_condor strategy P&L", b_str, 50),
        ("standard_risk_report (15 shocks)", b_scn, 100),
    ]
    for name_, b_, target_ in rows_:
        status_ = "PASS" if b_["p99_ms"] < target_ else "WARN"
        print(f"{name_:<40} {b_['mean_ms']:>8.2f} {b_['p99_ms']:>8.2f} "
              f"{'< ' + str(target_) + 'ms':>10} {status_}")

