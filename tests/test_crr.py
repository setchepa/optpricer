"""Tests for CRR binomial tree American option pricing."""

import math
import time
import pytest
import numpy as np

from engine.models.crr import crr_price, crr_price_safe, crr_greeks
from engine.models.black_scholes import bs_price
from engine.iv_solver import solve_iv
from engine import dispatcher


class TestCRRPricing:

    def test_european_convergence_no_dividend_call(self):
        """CRR N=500 converges to BS European within 0.1%."""
        bs_p = bs_price(S=100, K=100, T=1.0, r=0.05, sigma=0.20, q=0.0)
        crr_p = crr_price(S=100, K=100, T=1.0, r=0.05, sigma=0.20,
                          q=0.0, option_type="call", N=500)
        assert abs(crr_p - bs_p) / bs_p < 0.001

    def test_no_dividend_call_equals_european(self):
        """American call without dividends equals European call."""
        for S, K, T, sigma in [(100, 100, 1.0, 0.20), (110, 100, 0.5, 0.30)]:
            euro = bs_price(S=S, K=K, T=T, r=0.05, sigma=sigma, q=0.0)
            crr = crr_price(S=S, K=K, T=T, r=0.05, sigma=sigma,
                            q=0.0, option_type="call", N=200)
            assert abs(crr - euro) / euro < 0.001

    def test_american_put_geq_european_put(self):
        """American put >= European put."""
        for S, K, T, q in [(90, 100, 1.0, 0.0), (100, 100, 0.5, 0.02),
                           (80, 100, 2.0, 0.0)]:
            euro = bs_price(S=S, K=K, T=T, r=0.05, sigma=0.20,
                            q=q, option_type="put")
            crr = crr_price(S=S, K=K, T=T, r=0.05, sigma=0.20,
                            q=q, option_type="put", N=150)
            assert crr >= euro - 1e-4

    def test_american_geq_intrinsic(self):
        for S, K, opt in [(110, 100, "call"), (90, 100, "put"), (100, 100, "put")]:
            price = crr_price(S=S, K=K, T=1.0, r=0.05, sigma=0.20,
                              q=0.02, option_type=opt, N=150)
            intrinsic = max(0.0, (S - K) if opt == "call" else (K - S))
            assert price >= intrinsic - 1e-6

    def test_hull_example_21_3(self):
        """Hull 21.3: American put S=50, K=50, T=5/12, r=10%, sigma=40%."""
        price = crr_price(S=50, K=50, T=5 / 12, r=0.10, sigma=0.40,
                          q=0.0, option_type="put", N=500)
        # CRR gives ~4.28 at N=500; Hull's 4.08 uses a different method.
        # The CRR value converges to the true American price from above.
        assert abs(price - 4.28) < 0.10, f"Expected ~4.28, got {price:.4f}"

    def test_monotone_in_sigma_put(self):
        """CRR put must be monotonically increasing in sigma."""
        sigmas = np.linspace(0.05, 1.50, 30)
        prices = [crr_price(S=580, K=580, T=0.25, r=0.05,
                            sigma=float(s), q=0.013,
                            option_type="put", N=100)
                  for s in sigmas]
        for i in range(len(prices) - 1):
            assert prices[i] <= prices[i + 1] + 1e-8, \
                f"Not monotone at sigma={sigmas[i]:.3f}"

    def test_performance_n150(self):
        """CRR N=150 must complete in < 5ms."""
        times = []
        for _ in range(100):
            t0 = time.perf_counter()
            crr_price(S=100, K=100, T=1.0, r=0.05, sigma=0.20,
                      q=0.02, option_type="put", N=150)
            times.append(time.perf_counter() - t0)
        p99_ms = sorted(times)[98] * 1000
        assert p99_ms < 5.0, f"p99={p99_ms:.2f}ms exceeds 5ms"

    def test_degenerate(self):
        assert crr_price(S=110, K=100, T=0.0, r=0.05, sigma=0.20,
                         option_type="call") == 10.0

    def test_safe_wrapper(self):
        r = crr_price_safe(S=100, K=100, T=1.0, r=0.05, sigma=0.20,
                           q=0.02, option_type="put")
        assert r["model"] == "crr_american"
        assert r["early_exercise_premium"] >= 0
        assert r["N"] == 150

    def test_safe_validation(self):
        with pytest.raises(ValueError):
            crr_price_safe(S=-100, K=100, T=1.0, r=0.05, sigma=0.20)
        with pytest.raises(ValueError):
            crr_price_safe(S=100, K=-100, T=1.0, r=0.05, sigma=0.20)
        with pytest.raises(ValueError):
            crr_price_safe(S=100, K=100, T=-1.0, r=0.05, sigma=0.20)
        with pytest.raises(ValueError):
            crr_price_safe(S=100, K=100, T=1.0, r=0.05, sigma=25.0)
        with pytest.raises(ValueError):
            crr_price_safe(S=100, K=100, T=1.0, r=0.05, sigma=0.20,
                           option_type="straddle")
        with pytest.raises(ValueError, match="finite"):
            crr_price_safe(S=float("nan"), K=100, T=1.0, r=0.05, sigma=0.20)

    def test_safe_degenerate(self):
        r = crr_price_safe(S=110, K=100, T=0.0, r=0.05, sigma=0.20)
        assert r["degenerate"] is True
        assert r["price"] == 10.0

    def test_safe_call_with_dividend(self):
        """Cover the call branch in crr_price_safe intrinsic calc."""
        r = crr_price_safe(S=100, K=100, T=1.0, r=0.05, sigma=0.20,
                           q=0.03, option_type="call")
        assert r["price"] > 0
        assert r["model"] == "crr_american"
        assert r["early_exercise_premium"] >= 0


class TestCRRIVRoundTrips:

    @pytest.mark.parametrize("sigma_true", [0.10, 0.15, 0.20,
                                            0.30, 0.40, 0.60, 0.80, 1.00])
    @pytest.mark.parametrize("S,K", [(580, 580), (580, 560), (580, 600)])
    def test_put_iv_round_trip(self, sigma_true, S, K):
        """The core test BAW failed: put IV round-trips."""
        price = crr_price(S=S, K=K, T=0.25, r=0.05, sigma=sigma_true,
                          q=0.013, option_type="put", N=150)
        if price < 1e-6:
            pytest.skip("Price too small")
        result = solve_iv(S_or_F=S, K=K, T=0.25, r=0.05,
                          market_price=price, q=0.013,
                          option_type="put", model="crr")
        assert result["converged"], f"sigma={sigma_true},S={S},K={K}: not converged"
        assert abs(result["iv"] - sigma_true) < 1e-3, \
            f"sigma={sigma_true}: got {result['iv']:.5f}"

    @pytest.mark.parametrize("sigma_true", [0.10, 0.20, 0.40, 0.80])
    def test_call_iv_round_trip(self, sigma_true):
        price = crr_price(S=100, K=100, T=1.0, r=0.05, sigma=sigma_true,
                          q=0.02, option_type="call", N=150)
        result = solve_iv(S_or_F=100, K=100, T=1.0, r=0.05,
                          market_price=price, q=0.02,
                          option_type="call", model="crr")
        assert result["converged"]
        assert abs(result["iv"] - sigma_true) < 1e-3

    def test_crr_iv_leq_bs_iv_for_put(self):
        """CRR IV <= BS IV for puts (early exercise premium not in vol)."""
        sigma_true = 0.20
        amer_price = crr_price(S=580, K=580, T=0.25, r=0.05,
                               sigma=sigma_true, q=0.013,
                               option_type="put", N=150)
        crr_result = solve_iv(S_or_F=580, K=580, T=0.25, r=0.05,
                              market_price=amer_price, q=0.013,
                              option_type="put", model="crr")
        bs_result = solve_iv(S_or_F=580, K=580, T=0.25, r=0.05,
                             market_price=amer_price, q=0.013,
                             option_type="put", model="bs")
        assert crr_result["converged"] and bs_result["converged"]
        assert abs(crr_result["iv"] - sigma_true) < 1e-3
        assert bs_result["iv"] >= crr_result["iv"] - 1e-4


class TestCRRGreeks:

    def test_sign_constraints(self):
        for ot in ["call", "put"]:
            g = crr_greeks(S=100, K=100, T=1.0, r=0.05, sigma=0.20,
                           q=0.02, option_type=ot)
            for key, val in g.items():
                if isinstance(val, float):
                    assert math.isfinite(val), f"{ot}.{key} not finite"
            assert g["gamma"] > 0
            assert g["vega"] > 0
            if ot == "call":
                assert 0 < g["delta"] < 1
            else:
                assert -1 < g["delta"] < 0

    def test_degenerate(self):
        g = crr_greeks(S=110, K=100, T=0.0, r=0.05, sigma=0.20)
        assert g["degenerate"] is True
        assert g["delta"] == 1.0

    def test_nan_raises(self):
        with pytest.raises(ValueError, match="finite"):
            crr_greeks(S=float("nan"), K=100, T=1.0, r=0.05, sigma=0.20)

    def test_near_expiry_theta(self):
        """Cover the one-sided theta path for small T."""
        g = crr_greeks(S=100, K=100, T=0.005, r=0.05, sigma=0.20,
                       q=0.02, option_type="put")
        assert math.isfinite(g["theta"])


class TestCRRDispatcher:

    def test_price(self):
        r = dispatcher.price({"model": "crr", "S": 100, "K": 100, "T": 1.0,
                              "r": 0.05, "sigma": 0.20, "q": 0.02,
                              "option_type": "put"})
        assert r["price"] > 0
        assert r["model"] == "crr_american"
        assert "bounds_check" in r

    def test_greeks(self):
        g = dispatcher.greeks({"model": "crr", "S": 100, "K": 100, "T": 1.0,
                               "r": 0.05, "sigma": 0.20, "q": 0.02,
                               "option_type": "put"})
        assert -1 < g["delta"] < 0

    def test_implied_vol(self):
        price = crr_price(S=100, K=100, T=1.0, r=0.05, sigma=0.20,
                          q=0.02, option_type="put", N=150)
        iv = dispatcher.implied_vol({"model": "crr", "S_or_F": 100, "K": 100,
                                     "T": 1.0, "r": 0.05,
                                     "market_price": price,
                                     "q": 0.02, "option_type": "put"})
        assert iv["converged"]
        assert abs(iv["iv"] - 0.20) < 1e-3


class TestCRRIVSolverEdgeCases:

    def test_preflight_negative_price(self):
        r = solve_iv(S_or_F=100, K=100, T=1.0, r=0.05,
                     market_price=-1.0, model="crr")
        assert not r["converged"]

    def test_preflight_below_intrinsic(self):
        r = solve_iv(S_or_F=200, K=100, T=1.0, r=0.05,
                     market_price=0.01, option_type="call", model="crr")
        assert not r["converged"]
        assert "intrinsic" in r["error"]

    def test_preflight_zero_tv(self):
        r = solve_iv(S_or_F=110, K=100, T=1.0, r=0.0,
                     market_price=10.0, model="crr")
        assert not r["converged"]

    def test_no_solution(self):
        r = solve_iv(S_or_F=100, K=100, T=1.0, r=0.05,
                     market_price=150.0, model="crr")
        assert not r["converged"]
        assert "no_solution" in r["error"]

    def test_nan_price(self):
        r = solve_iv(S_or_F=100, K=100, T=1.0, r=0.05,
                     market_price=float("nan"), model="crr")
        assert not r["converged"]

    def test_inf_spot_raises(self):
        with pytest.raises(ValueError, match="finite"):
            solve_iv(S_or_F=float("inf"), K=100, T=1.0, r=0.05,
                     market_price=5.0, model="crr")

    def test_european_iv_in_result(self):
        price = crr_price(S=100, K=100, T=1.0, r=0.05, sigma=0.20,
                          q=0.02, option_type="put", N=150)
        r = solve_iv(S_or_F=100, K=100, T=1.0, r=0.05,
                     market_price=price, q=0.02,
                     option_type="put", model="crr")
        assert r["converged"]
        assert r["european_iv"] is not None
        assert r["early_exercise_premium"] is not None
        assert r["early_exercise_premium"] >= 0
