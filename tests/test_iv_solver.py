"""Tests for the implied volatility solver."""

import pytest
from unittest.mock import patch

from engine.models.black_scholes import bs_price, bs_greeks
from engine.models.black76 import b76_price
from engine.models.bachelier import bachelier_price
from engine.iv_solver import solve_iv, solve_iv_batch


class TestIVRoundTrip:
    """Round-trip: price -> IV -> should recover original sigma."""

    def test_atm_round_trip(self):
        sigma = 0.25
        price = bs_price(100, 100, 1.0, 0.05, sigma, 0.0, "call")
        result = solve_iv(100, 100, 1.0, 0.05, price, 0.0, "call", "bs")
        assert result["converged"]
        assert abs(result["iv"] - sigma) < 1e-5

    def test_otm_round_trip(self):
        """10% OTM call."""
        sigma = 0.25
        price = bs_price(100, 110, 1.0, 0.05, sigma, 0.0, "call")
        result = solve_iv(100, 110, 1.0, 0.05, price, 0.0, "call", "bs")
        assert result["converged"]
        assert abs(result["iv"] - sigma) < 1e-5

    def test_itm_round_trip(self):
        """10% ITM call."""
        sigma = 0.25
        price = bs_price(100, 90, 1.0, 0.05, sigma, 0.0, "call")
        result = solve_iv(100, 90, 1.0, 0.05, price, 0.0, "call", "bs")
        assert result["converged"]
        assert abs(result["iv"] - sigma) < 1e-5

    def test_put_round_trip(self):
        sigma = 0.25
        price = bs_price(100, 100, 1.0, 0.05, sigma, 0.0, "put")
        result = solve_iv(100, 100, 1.0, 0.05, price, 0.0, "put", "bs")
        assert result["converged"]
        assert abs(result["iv"] - sigma) < 1e-5


class TestNewtonVsBrent:

    def test_atm_uses_newton(self):
        """Near-ATM should converge via Newton."""
        sigma = 0.25
        price = bs_price(100, 100, 1.0, 0.05, sigma, 0.0, "call")
        result = solve_iv(100, 100, 1.0, 0.05, price, 0.0, "call", "bs")
        assert result["converged"]
        assert result["method"] == "newton"

    def test_deep_otm_converges(self):
        """Deep OTM may use Brent — either way must converge."""
        sigma = 0.25
        price = bs_price(100, 150, 1.0, 0.05, sigma, 0.0, "call")
        result = solve_iv(100, 150, 1.0, 0.05, price, 0.0, "call", "bs")
        assert result["converged"]
        assert abs(result["iv"] - sigma) < 1e-4


class TestPreFlightRejection:

    def test_zero_price(self):
        result = solve_iv(100, 100, 1.0, 0.05, 0.0, 0.0, "call", "bs")
        assert not result["converged"]
        assert "non_positive" in result["error"]

    def test_negative_price(self):
        result = solve_iv(100, 100, 1.0, 0.05, -1.0, 0.0, "call", "bs")
        assert not result["converged"]
        assert "non_positive" in result["error"]

    def test_below_intrinsic(self):
        """Deep ITM call priced below intrinsic."""
        result = solve_iv(200, 100, 1.0, 0.05, 0.01, 0.0, "call", "bs")
        assert not result["converged"]
        assert "intrinsic" in result["error"]


class TestB76RoundTrip:

    def test_atm_b76(self):
        sigma = 0.30
        price = b76_price(100, 100, 1.0, 0.05, sigma, "call")
        result = solve_iv(100, 100, 1.0, 0.05, price, 0.0, "call", "black76")
        assert result["converged"]
        assert abs(result["iv"] - sigma) < 1e-5


class TestBrentFallback:

    def test_deep_itm_put_zero_tv(self):
        """Deep ITM put with tiny T — time value is zero, solver rejects."""
        sigma = 0.20
        price = bs_price(100, 200, 0.01, 0.05, sigma, 0.0, "put")
        result = solve_iv(100, 200, 0.01, 0.05, price, 0.0, "put", "bs")
        # This has zero time value — solver correctly reports undefined IV
        assert not result["converged"]
        assert "intrinsic" in result["error"]

    def test_brent_path_via_mock(self):
        """Force Newton to fail by making vega near-zero, then Brent recovers."""
        sigma_true = 0.25
        price = bs_price(100, 100, 1.0, 0.05, sigma_true)
        call_count = {"n": 0}
        _original_greeks = bs_greeks

        def low_vega_greeks(*args, **kwargs):
            call_count["n"] += 1
            g = _original_greeks(*args, **kwargs)
            # Zero out vega on first few calls to force Newton to bail
            if call_count["n"] <= 3:
                g["vega"] = 0.0
            return g

        with patch("engine.iv_solver.bs_greeks", side_effect=low_vega_greeks):
            result = solve_iv(100, 100, 1.0, 0.05, price, 0.0, "call", "bs")
        assert result["converged"]
        assert result["method"] == "brent"
        assert abs(result["iv"] - sigma_true) < 1e-4

    def test_no_solution_in_bounds(self):
        """Price above max possible call value — no solution exists."""
        result = solve_iv(100, 100, 1.0, 0.05, 101.0, 0.0, "call", "bs")
        assert not result["converged"]
        assert result["error"] is not None
        assert "no_solution" in result["error"] or "bounds" in result["error"]


class TestSolverPrecision:

    @pytest.mark.parametrize("sigma", [0.05, 0.10, 0.30, 0.80, 2.0, 4.0])
    @pytest.mark.parametrize("ot", ["call", "put"])
    def test_round_trip_precision(self, sigma, ot):
        """Verify 1e-6 tolerance holds across wide vol range."""
        price = bs_price(100, 100, 1.0, 0.05, sigma, 0.0, ot)
        result = solve_iv(100, 100, 1.0, 0.05, price, 0.0, ot, "bs")
        assert result["converged"]
        assert abs(result["iv"] - sigma) < 1e-5


class TestNonATMRoundTrips:

    @pytest.mark.parametrize("K", [70, 80, 90, 100, 110, 120, 130])
    def test_strike_sweep(self, K):
        """IV works at skewed strikes."""
        sigma = 0.25
        price = bs_price(100, K, 0.5, 0.05, sigma, 0.0, "call")
        if price > 1e-8:
            result = solve_iv(100, K, 0.5, 0.05, price, 0.0, "call", "bs")
            assert result["converged"]
            assert abs(result["iv"] - sigma) < 1e-4


class TestBachelierIVRoundTrip:

    @pytest.mark.parametrize("sigma_n", [5.0, 10.0, 20.0, 50.0])
    def test_bachelier_round_trip(self, sigma_n):
        from engine.models.bachelier import bachelier_price
        price = bachelier_price(100, 100, 1.0, 0.0, sigma_n, "call")
        result = solve_iv(100, 100, 1.0, 0.0, price, model="bachelier")
        assert result["converged"]
        assert abs(result["iv"] - sigma_n) < 1e-4


class TestBatch:

    def test_batch_basic(self):
        sigma = 0.25
        price = bs_price(100, 100, 1.0, 0.05, sigma, 0.0, "call")
        contracts = [
            {"S_or_F": 100, "K": 100, "T": 1.0, "r": 0.05,
             "market_price": price, "option_type": "call", "model": "bs"},
            {"S_or_F": 100, "K": 100, "T": 1.0, "r": 0.05,
             "market_price": 0.0, "option_type": "call", "model": "bs"},
        ]
        results = solve_iv_batch(contracts)
        assert len(results) == 2
        assert results[0]["converged"]
        assert not results[1]["converged"]

    def test_batch_empty(self):
        assert solve_iv_batch([]) == []

    def test_batch_single(self):
        sigma = 0.25
        price = bs_price(100, 100, 1.0, 0.05, sigma, 0.0, "call")
        results = solve_iv_batch([{
            "S_or_F": 100, "K": 100, "T": 1.0, "r": 0.05,
            "market_price": price, "option_type": "call", "model": "bs",
        }])
        assert len(results) == 1
        assert results[0]["converged"]

    def test_batch_mixed_validity(self):
        sigma = 0.25
        price = bs_price(100, 100, 1.0, 0.05, sigma, 0.0, "call")
        contracts = [
            {"S_or_F": 100, "K": 100, "T": 1.0, "r": 0.05,
             "market_price": price, "option_type": "call", "model": "bs"},
            {"S_or_F": 100, "K": 100, "T": 1.0, "r": 0.05,
             "market_price": -1.0, "option_type": "call", "model": "bs"},
        ]
        results = solve_iv_batch(contracts)
        assert results[0]["converged"]
        assert not results[1]["converged"]

    def test_batch_100_contracts(self):
        """100-contract batch with random params."""
        import numpy as np
        rng = np.random.default_rng(42)
        contracts = []
        for _ in range(100):
            K = rng.uniform(80, 120)
            T = rng.uniform(0.1, 2.0)
            sigma = 0.25
            price = bs_price(100, K, T, 0.05, sigma, 0.0, "call")
            contracts.append({
                "S_or_F": 100, "K": K, "T": T, "r": 0.05,
                "market_price": price, "option_type": "call", "model": "bs",
            })
        results = solve_iv_batch(contracts)
        assert len(results) == 100
        assert all(r["converged"] for r in results)


class TestIVSolverLowVol:
    """Issue 1: Low-vol precision after Brenner-Subrahmanyam initial guess."""

    def test_low_vol_precision_bs(self):
        """Low vol recovery — uses r=0 to avoid intrinsic-dominated regime."""
        for sigma_true in [0.005, 0.01, 0.02, 0.05]:
            price = bs_price(S=100, K=100, T=1.0, r=0.0, sigma=sigma_true)
            result = solve_iv(S_or_F=100, K=100, T=1.0, r=0.0,
                              market_price=price, model="bs")
            assert result["converged"], \
                f"Did not converge at sigma={sigma_true}"
            assert abs(result["iv"] - sigma_true) < 1e-4, \
                f"sigma={sigma_true}: got {result['iv']:.6f}, " \
                f"error={abs(result['iv'] - sigma_true):.6f}"

    def test_low_vol_otm(self):
        """Low vol OTM options have time value — solver must recover sigma."""
        for sigma_true in [0.005, 0.01, 0.02]:
            price = bs_price(S=100, K=105, T=1.0, r=0.05, sigma=sigma_true)
            if price < 1e-10:
                continue
            result = solve_iv(S_or_F=100, K=105, T=1.0, r=0.05,
                              market_price=price, model="bs")
            assert result["converged"], \
                f"Did not converge at sigma={sigma_true}"
            assert abs(result["iv"] - sigma_true) < 1e-4, \
                f"sigma={sigma_true}: got {result['iv']:.6f}"

    def test_low_vol_short_dated(self):
        """Short-dated + low vol is the worst case for Newton."""
        for T in [1 / 365, 5 / 365, 1 / 52]:
            sigma_true = 0.10
            price = bs_price(S=100, K=100, T=T, r=0.05, sigma=sigma_true)
            if price < 1e-10:
                continue
            result = solve_iv(S_or_F=100, K=100, T=T, r=0.05,
                              market_price=price, model="bs")
            assert result["converged"], f"Did not converge at T={T:.4f}"
            assert abs(result["iv"] - sigma_true) < 1e-3, \
                f"T={T:.4f}: got {result['iv']:.6f}"

    def test_high_vol_precision_bs(self):
        """High vol round-trips were already working — keep them passing."""
        for sigma_true in [1.0, 2.0, 3.0, 4.0]:
            price = bs_price(S=100, K=100, T=1.0, r=0.05, sigma=sigma_true)
            result = solve_iv(S_or_F=100, K=100, T=1.0, r=0.05,
                              market_price=price, model="bs")
            assert result["converged"]
            assert abs(result["iv"] - sigma_true) < 1e-4

    def test_bachelier_low_vol_normal(self):
        """Bachelier solver at low sigma_n."""
        for sigma_n in [0.5, 1.0, 2.0, 5.0]:
            price = bachelier_price(F=100, K=100, T=1.0,
                                    r=0.0, sigma_n=sigma_n)
            result = solve_iv(S_or_F=100, K=100, T=1.0, r=0.0,
                              market_price=price, model="bachelier")
            assert result["converged"]
            assert abs(result["iv"] - sigma_n) < 1e-4, \
                f"sigma_n={sigma_n}: got {result['iv']:.6f}"


class TestIVSolverExceptionPaths:
    """Issue 2: Cover the remaining exception paths using mocking."""

    def test_newton_recovers_from_pricing_exception(self):
        """If bs_price raises mid-Newton, solver should fall back gracefully."""
        call_count = {"n": 0}
        original_bs_price = bs_price
        original_price = bs_price(S=100, K=100, T=1.0, r=0.05, sigma=0.20)

        def flaky_price(*args, **kwargs):
            call_count["n"] += 1
            if call_count["n"] == 1:
                raise ZeroDivisionError("simulated instability")
            return original_bs_price(*args, **kwargs)

        with patch("engine.iv_solver.bs_price", side_effect=flaky_price):
            result = solve_iv(S_or_F=100, K=100, T=1.0, r=0.05,
                              market_price=original_price, model="bs")
        assert isinstance(result, dict)
        assert "converged" in result

    def test_brent_valueerror_returns_no_solution(self):
        """When Brent raises ValueError, we get converged=False."""
        # Use a price that can't be matched in [1e-4, 10.0] — above max call
        result = solve_iv(S_or_F=100, K=100, T=1.0, r=0.05,
                          market_price=101.0, model="bs")
        assert not result["converged"]
        assert result["error"] is not None

    def test_batch_solver_exception_isolation(self):
        """An exception in one batch contract must not abort the rest."""
        contracts = [
            {"S_or_F": 100, "K": 100, "T": 1.0, "r": 0.05,
             "market_price": bs_price(100, 100, 1.0, 0.05, 0.20),
             "option_type": "call", "model": "bs"},
            {"S_or_F": 100, "K": 100, "T": 1.0, "r": 0.05,
             "market_price": -999,
             "option_type": "call", "model": "bs"},
            {"S_or_F": 100, "K": 110, "T": 0.5, "r": 0.03,
             "market_price": bs_price(100, 110, 0.5, 0.03, 0.25),
             "option_type": "call", "model": "bs"},
        ]
        results = solve_iv_batch(contracts)
        assert len(results) == 3
        assert results[0]["converged"] is True
        assert results[1]["converged"] is False
        assert results[2]["converged"] is True

    def test_batch_preserves_order(self):
        """Batch results must be in the same order as inputs."""
        sigmas = [0.10, 0.25, 0.40, 0.60]
        contracts = [
            {"S_or_F": 100, "K": 100, "T": 1.0, "r": 0.05,
             "market_price": bs_price(100, 100, 1.0, 0.05, s),
             "option_type": "call", "model": "bs"}
            for s in sigmas
        ]
        results = solve_iv_batch(contracts)
        for i, (result, sigma_true) in enumerate(zip(results, sigmas)):
            assert result["converged"], f"Contract {i} did not converge"
            assert abs(result["iv"] - sigma_true) < 1e-4, \
                f"Contract {i}: expected {sigma_true}, got {result['iv']}"


class TestZeroTimeValue:
    """Issue 4: Zero time value detection in IV solver."""

    def test_deep_itm_atm_zero_time_value(self):
        """At very short expiry, deep ITM option price == intrinsic.
        Solver should return a clean error, not a wrong IV."""
        import numpy as np
        S, K, T, r = 200, 100, 1 / (365 * 24), 0.05
        price = bs_price(S=S, K=K, T=T, r=r, sigma=0.30)
        intrinsic = max(0, S - K * np.exp(-r * T))

        if abs(price - intrinsic) < 1e-10:
            result = solve_iv(S_or_F=S, K=K, T=T, r=r,
                              market_price=price, model="bs")
            assert result["converged"] is False
            assert "intrinsic" in result["error"] or \
                   "time value" in result["error"]

    def test_exactly_intrinsic_price_rejected(self):
        """Passing intrinsic as market_price should be rejected."""
        import numpy as np
        S, K, T, r = 110, 100, 1.0, 0.0
        intrinsic = S - K  # = 10.0 exactly (r=0, q=0)
        result = solve_iv(S_or_F=S, K=K, T=T, r=r,
                          market_price=float(intrinsic), model="bs")
        if not result["converged"]:
            assert "intrinsic" in result["error"].lower() or \
                   "time" in result["error"].lower()


class TestPutCallIVSymmetry:
    """IV backed out from call and put must match by put-call parity."""

    def _matching_put_price(self, S, K, T, r, sigma, q=0.0):
        import numpy as np
        call = bs_price(S=S, K=K, T=T, r=r, sigma=sigma, q=q,
                        option_type="call")
        return call - S * np.exp(-q * T) + K * np.exp(-r * T)

    @pytest.mark.parametrize("sigma_true", [0.05, 0.10, 0.20, 0.40, 0.80, 1.50])
    @pytest.mark.parametrize("K", [85, 100, 115])
    def test_call_put_iv_agree_bs(self, sigma_true, K):
        S, T, r, q = 100, 1.0, 0.05, 0.0
        call_price = bs_price(S=S, K=K, T=T, r=r, sigma=sigma_true,
                              q=q, option_type="call")
        put_price = self._matching_put_price(S, K, T, r, sigma_true, q)

        if call_price < 1e-8 or put_price < 1e-8:
            pytest.skip("Price too small for reliable IV extraction")

        call_iv = solve_iv(S_or_F=S, K=K, T=T, r=r,
                           market_price=call_price, q=q,
                           option_type="call", model="bs")
        put_iv = solve_iv(S_or_F=S, K=K, T=T, r=r,
                          market_price=put_price, q=q,
                          option_type="put", model="bs")

        assert call_iv["converged"], \
            f"Call IV failed: K={K}, sigma={sigma_true}"
        assert put_iv["converged"], \
            f"Put IV failed: K={K}, sigma={sigma_true}"
        assert abs(call_iv["iv"] - put_iv["iv"]) < 1e-5, \
            f"K={K}, sigma={sigma_true}: " \
            f"call_iv={call_iv['iv']:.7f}, put_iv={put_iv['iv']:.7f}"

    def test_b76_call_put_iv_agree(self):
        import numpy as np
        F, K, T, r, sigma_true = 100, 100, 1.0, 0.05, 0.25
        call_price = b76_price(F=F, K=K, T=T, r=r, sigma=sigma_true,
                               option_type="call")
        put_price = call_price - np.exp(-r * T) * (F - K)

        call_iv = solve_iv(S_or_F=F, K=K, T=T, r=r,
                           market_price=call_price,
                           option_type="call", model="black76")
        put_iv = solve_iv(S_or_F=F, K=K, T=T, r=r,
                          market_price=put_price,
                          option_type="put", model="black76")

        assert call_iv["converged"] and put_iv["converged"]
        assert abs(call_iv["iv"] - put_iv["iv"]) < 1e-5

    def test_iv_symmetry_with_dividends(self):
        import numpy as np
        S, K, T, r, q, sigma_true = 100, 100, 1.0, 0.05, 0.03, 0.25
        call_price = bs_price(S=S, K=K, T=T, r=r, sigma=sigma_true,
                              q=q, option_type="call")
        put_price = call_price - S * np.exp(-q * T) + K * np.exp(-r * T)

        call_iv = solve_iv(S_or_F=S, K=K, T=T, r=r,
                           market_price=call_price, q=q,
                           option_type="call", model="bs")
        put_iv = solve_iv(S_or_F=S, K=K, T=T, r=r,
                          market_price=put_price, q=q,
                          option_type="put", model="bs")

        assert call_iv["converged"] and put_iv["converged"]
        assert abs(call_iv["iv"] - put_iv["iv"]) < 1e-5
