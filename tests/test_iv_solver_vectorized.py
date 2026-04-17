"""Tests for the vectorized batch IV solver."""

import time
import numpy as np
import pytest

from engine.models.black_scholes import bs_price
from engine.models.black76 import b76_price
from engine.iv_solver import solve_iv_batch
from engine.iv_solver_vectorized import solve_iv_batch_vec


class TestVectorizedSolver:

    def test_output_identical_to_scalar(self):
        """Vectorized result must be numerically identical to scalar solver."""
        sigmas = [0.10, 0.20, 0.30, 0.40, 0.50]
        contracts = [
            {"S_or_F": 100, "K": K, "T": T, "r": 0.05, "q": 0.0,
             "market_price": bs_price(100, K, T, 0.05, sigma),
             "option_type": opt, "model": "bs"}
            for K in [90, 100, 110]
            for T in [0.25, 1.0]
            for sigma in sigmas
            for opt in ["call", "put"]
        ]
        scalar_results = solve_iv_batch(contracts)
        vec_results = solve_iv_batch_vec(contracts)

        assert len(scalar_results) == len(vec_results)
        for i, (s, v) in enumerate(zip(scalar_results, vec_results)):
            assert s["converged"] == v["converged"], \
                f"Contract {i} convergence mismatch"
            if s["converged"] and v["converged"]:
                assert abs(s["iv"] - v["iv"]) < 1e-6, \
                    f"Contract {i}: scalar={s['iv']:.8f}, vec={v['iv']:.8f}"

    def test_order_preserved(self):
        """Results must be in the same order as input contracts."""
        true_sigmas = [0.10, 0.25, 0.40, 0.60, 0.80]
        contracts = [
            {"S_or_F": 100, "K": 100, "T": 1.0, "r": 0.05, "q": 0.0,
             "market_price": bs_price(100, 100, 1.0, 0.05, s),
             "option_type": "call", "model": "bs"}
            for s in true_sigmas
        ]
        results = solve_iv_batch_vec(contracts)
        for i, (r, s) in enumerate(zip(results, true_sigmas)):
            assert r["converged"], f"Contract {i} did not converge"
            assert abs(r["iv"] - s) < 1e-5, \
                f"Contract {i}: expected {s}, got {r['iv']}"

    def test_mixed_validity_in_batch(self):
        """Invalid contracts must not corrupt valid neighbours."""
        contracts = [
            {"S_or_F": 100, "K": 100, "T": 1.0, "r": 0.05,
             "market_price": bs_price(100, 100, 1.0, 0.05, 0.20),
             "option_type": "call", "model": "bs"},
            {"S_or_F": 100, "K": 100, "T": 1.0, "r": 0.05,
             "market_price": -1.0,
             "option_type": "call", "model": "bs"},
            {"S_or_F": 100, "K": 110, "T": 0.5, "r": 0.05,
             "market_price": bs_price(100, 110, 0.5, 0.05, 0.25),
             "option_type": "call", "model": "bs"},
        ]
        results = solve_iv_batch_vec(contracts)
        assert results[0]["converged"] is True
        assert results[1]["converged"] is False
        assert results[2]["converged"] is True
        assert abs(results[0]["iv"] - 0.20) < 1e-5
        assert abs(results[2]["iv"] - 0.25) < 1e-5

    def test_500_contract_performance(self):
        """Vectorized batch must complete 500 contracts in < 100ms."""
        rng = np.random.default_rng(42)
        sigmas_true = rng.uniform(0.05, 1.5, 500)
        strikes = rng.uniform(80, 120, 500)
        contracts = [
            {"S_or_F": 100, "K": float(K), "T": 1.0, "r": 0.05, "q": 0.0,
             "market_price": bs_price(100, float(K), 1.0, 0.05, float(s)),
             "option_type": "call", "model": "bs"}
            for K, s in zip(strikes, sigmas_true)
        ]
        t0 = time.perf_counter()
        results = solve_iv_batch_vec(contracts)
        elapsed_ms = (time.perf_counter() - t0) * 1000

        all_converged = all(r["converged"] for r in results)
        assert all_converged, "Some contracts failed to converge"
        assert elapsed_ms < 100, \
            f"Vectorized batch(500) took {elapsed_ms:.1f}ms — target < 100ms"

    def test_mixed_model_batch_routes_to_scalar(self):
        """A batch with mixed models (bs + black76) must still return
        correct results — routed to scalar fallback."""
        contracts = [
            {"S_or_F": 100, "K": 100, "T": 1.0, "r": 0.05,
             "market_price": bs_price(100, 100, 1.0, 0.05, 0.20),
             "option_type": "call", "model": "bs"},
            {"S_or_F": 100, "K": 100, "T": 1.0, "r": 0.05,
             "market_price": b76_price(100, 100, 1.0, 0.05, 0.20),
             "option_type": "call", "model": "black76"},
        ]
        results = solve_iv_batch_vec(contracts)
        assert results[0]["converged"] and results[1]["converged"]
        assert abs(results[0]["iv"] - 0.20) < 1e-5
        assert abs(results[1]["iv"] - 0.20) < 1e-5

    def test_empty_batch(self):
        assert solve_iv_batch_vec([]) == []

    def test_all_invalid(self):
        """Batch where all contracts fail pre-flight."""
        contracts = [
            {"S_or_F": 100, "K": 100, "T": 1.0, "r": 0.05,
             "market_price": -1.0, "option_type": "call", "model": "bs"},
            {"S_or_F": 100, "K": 100, "T": 1.0, "r": 0.05,
             "market_price": 0.0, "option_type": "call", "model": "bs"},
        ]
        results = solve_iv_batch_vec(contracts)
        assert len(results) == 2
        assert not results[0]["converged"]
        assert not results[1]["converged"]

    def test_black76_vectorized(self):
        """B76 contracts should also vectorize."""
        contracts = [
            {"S_or_F": 100, "K": K, "T": 1.0, "r": 0.05,
             "market_price": b76_price(100, K, 1.0, 0.05, 0.25),
             "option_type": "call", "model": "black76"}
            for K in [90, 95, 100, 105, 110]
        ]
        results = solve_iv_batch_vec(contracts)
        assert all(r["converged"] for r in results)
        for r in results:
            assert abs(r["iv"] - 0.25) < 1e-5

    def test_put_contracts(self):
        """Puts should work correctly in vectorized mode."""
        contracts = [
            {"S_or_F": 100, "K": 100, "T": 1.0, "r": 0.05, "q": 0.0,
             "market_price": bs_price(100, 100, 1.0, 0.05, 0.30, 0.0, "put"),
             "option_type": "put", "model": "bs"},
        ]
        results = solve_iv_batch_vec(contracts)
        assert results[0]["converged"]
        assert abs(results[0]["iv"] - 0.30) < 1e-5


class TestVectorizedCoverageGaps:
    """Tests targeting the 3 uncovered lines in iv_solver_vectorized.py."""

    def test_zero_time_value_in_vec_batch(self):
        """Line 102: zero-TV detection in vectorized batch."""
        # Deep ITM call at very short expiry — price == intrinsic
        contracts = [
            {"S_or_F": 200, "K": 100, "T": 1 / (365 * 24), "r": 0.05,
             "market_price": bs_price(200, 100, 1 / (365 * 24), 0.05, 0.30),
             "option_type": "call", "model": "bs"},
        ]
        results = solve_iv_batch_vec(contracts)
        assert not results[0]["converged"]
        assert "intrinsic" in results[0]["error"]

    def test_all_below_intrinsic_or_zero_tv(self):
        """Line 113: early return when all valid contracts fail intrinsic/TV."""
        contracts = [
            # Below intrinsic
            {"S_or_F": 200, "K": 100, "T": 1.0, "r": 0.05,
             "market_price": 0.01, "option_type": "call", "model": "bs"},
            # Zero time value (deep ITM, tiny T)
            {"S_or_F": 200, "K": 100, "T": 1 / (365 * 24), "r": 0.05,
             "market_price": bs_price(200, 100, 1 / (365 * 24), 0.05, 0.30),
             "option_type": "call", "model": "bs"},
        ]
        results = solve_iv_batch_vec(contracts)
        assert len(results) == 2
        assert not results[0]["converged"]
        assert not results[1]["converged"]

    def test_brent_fallback_in_vec_batch(self):
        """Line 189: force a contract through Brent fallback in vec batch."""
        from unittest.mock import patch
        sigma_true = 0.25
        price = bs_price(100, 100, 1.0, 0.05, sigma_true)

        # Make norm.cdf return garbage to prevent Newton convergence,
        # but only during the vectorized Newton loop
        call_count = {"n": 0}
        original_cdf = None

        import scipy.stats
        original_cdf = scipy.stats.norm.cdf

        def bad_cdf_sometimes(x):
            call_count["n"] += 1
            # Return garbage for first few batched calls to prevent convergence
            if call_count["n"] <= 200:
                return original_cdf(x) + 999.0
            return original_cdf(x)

        contracts = [
            {"S_or_F": 100, "K": 100, "T": 1.0, "r": 0.05, "q": 0.0,
             "market_price": price, "option_type": "call", "model": "bs"},
        ]

        with patch("engine.iv_solver_vectorized.norm.cdf",
                   side_effect=bad_cdf_sometimes):
            results = solve_iv_batch_vec(contracts)

        # The scalar fallback should still converge
        assert results[0]["converged"]
        assert abs(results[0]["iv"] - sigma_true) < 1e-4


class TestDispatcherImpliedVolBatch:
    """Cover dispatcher.py:158 — implied_vol_batch."""

    def test_dispatcher_implied_vol_batch(self):
        from engine.dispatcher import implied_vol_batch
        sigma = 0.25
        price = bs_price(100, 100, 1.0, 0.05, sigma)
        contracts = [
            {"S_or_F": 100, "K": 100, "T": 1.0, "r": 0.05, "q": 0.0,
             "market_price": price, "option_type": "call", "model": "bs"},
        ]
        results = implied_vol_batch(contracts)
        assert len(results) == 1
        assert results[0]["converged"]
        assert abs(results[0]["iv"] - sigma) < 1e-5
