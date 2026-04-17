"""Tests for BAW implied volatility solver."""

import pytest
import numpy as np

from engine.models.baw import baw_price
from engine.models.black_scholes import bs_price
from engine.iv_solver import solve_iv

pytestmark = pytest.mark.filterwarnings("ignore::DeprecationWarning")


class TestBAWIVSolver:

    @pytest.mark.parametrize("sigma_true", [0.10, 0.20, 0.30, 0.50])
    def test_round_trip_atm_put(self, sigma_true):
        """Round-trip: price with BAW, recover with BAW IV solver."""
        price = baw_price(S=100, K=100, T=1.0, r=0.05,
                          sigma=sigma_true, q=0.02, option_type="put")
        result = solve_iv(S_or_F=100, K=100, T=1.0, r=0.05,
                          market_price=price, q=0.02,
                          option_type="put", model="baw")
        assert result["converged"], \
            f"BAW IV solver did not converge at sigma={sigma_true}"
        assert abs(result["iv"] - sigma_true) < 1e-4, \
            f"sigma={sigma_true}: got {result['iv']:.6f}"
        assert result["model"] == "baw_american"

    def test_round_trip_call_with_dividend(self):
        """American call with dividend."""
        sigma_true = 0.25
        price = baw_price(S=100, K=95, T=0.5, r=0.05,
                          sigma=sigma_true, q=0.04, option_type="call")
        result = solve_iv(S_or_F=100, K=95, T=0.5, r=0.05,
                          market_price=price, q=0.04,
                          option_type="call", model="baw")
        assert result["converged"]
        assert abs(result["iv"] - sigma_true) < 1e-4

    def test_baw_iv_vs_european_iv_for_put(self):
        """BAW IV <= European IV for puts (premium not absorbed into vol)."""
        sigma_true = 0.25
        amer_price = baw_price(S=90, K=100, T=1.0, r=0.05,
                               sigma=sigma_true, q=0.0, option_type="put")
        baw_result = solve_iv(S_or_F=90, K=100, T=1.0, r=0.05,
                              market_price=amer_price, q=0.0,
                              option_type="put", model="baw")
        bs_result = solve_iv(S_or_F=90, K=100, T=1.0, r=0.05,
                             market_price=amer_price, q=0.0,
                             option_type="put", model="bs")

        assert baw_result["converged"] and bs_result["converged"]
        assert abs(baw_result["iv"] - sigma_true) < 1e-4
        # BS IV absorbs the early exercise premium into vol
        assert bs_result["iv"] >= baw_result["iv"] - 1e-6

    def test_european_iv_field_populated(self):
        """solve_iv_baw should return european_iv for comparison."""
        price = baw_price(S=100, K=100, T=1.0, r=0.05,
                          sigma=0.20, q=0.02, option_type="put")
        result = solve_iv(S_or_F=100, K=100, T=1.0, r=0.05,
                          market_price=price, q=0.02,
                          option_type="put", model="baw")
        assert result["converged"]
        assert result["european_iv"] is not None

    def test_early_exercise_premium_field(self):
        """early_exercise_premium should be non-negative when converged."""
        # Use ATM put with dividend (has time value, not in exercise region)
        price = baw_price(S=100, K=100, T=1.0, r=0.05,
                          sigma=0.25, q=0.02, option_type="put")
        result = solve_iv(S_or_F=100, K=100, T=1.0, r=0.05,
                          market_price=price, q=0.02,
                          option_type="put", model="baw")
        assert result["converged"]
        if result["early_exercise_premium"] is not None:
            assert result["early_exercise_premium"] >= 0

    def test_preflight_rejections(self):
        r = solve_iv(S_or_F=100, K=100, T=1.0, r=0.05,
                     market_price=-1.0, model="baw")
        assert not r["converged"]
        assert "non_positive" in r["error"]

        r = solve_iv(S_or_F=200, K=100, T=1.0, r=0.05,
                     market_price=0.01, option_type="call", model="baw")
        assert not r["converged"]
        assert "intrinsic" in r["error"]

    def test_nan_market_price(self):
        r = solve_iv(S_or_F=100, K=100, T=1.0, r=0.05,
                     market_price=float("nan"), model="baw")
        assert not r["converged"]

    def test_inf_spot_raises(self):
        with pytest.raises(ValueError, match="finite"):
            solve_iv(S_or_F=float("inf"), K=100, T=1.0, r=0.05,
                     market_price=5.0, model="baw")

    def test_zero_time_value(self):
        """Price == intrinsic should be rejected cleanly."""
        r = solve_iv(S_or_F=110, K=100, T=1.0, r=0.0,
                     market_price=10.0, model="baw")
        assert not r["converged"]
        assert "intrinsic" in r["error"]

    def test_atm_initial_guess_path(self):
        """Cover the ATM initial guess branch (log_moneyness < 1e-10)."""
        sigma_true = 0.20
        # Use put to avoid the q=0 call shortcut
        price = baw_price(S=100, K=100, T=1.0, r=0.05,
                          sigma=sigma_true, q=0.02, option_type="put")
        result = solve_iv(S_or_F=100, K=100, T=1.0, r=0.05,
                          market_price=price, q=0.02,
                          option_type="put", model="baw")
        assert result["converged"]
        assert abs(result["iv"] - sigma_true) < 1e-4

    def test_otm_initial_guess_path(self):
        """Cover the away-from-ATM initial guess branch."""
        sigma_true = 0.25
        price = baw_price(S=100, K=120, T=0.5, r=0.05,
                          sigma=sigma_true, q=0.03, option_type="call")
        result = solve_iv(S_or_F=100, K=120, T=0.5, r=0.05,
                          market_price=price, q=0.03,
                          option_type="call", model="baw")
        assert result["converged"]
        assert abs(result["iv"] - sigma_true) < 1e-4

    def test_otm_put_round_trip(self):
        """OTM put round-trip exercises the main BAW IV path."""
        sigma_true = 0.30
        price = baw_price(S=100, K=90, T=0.5, r=0.05,
                          sigma=sigma_true, q=0.02, option_type="put")
        result = solve_iv(S_or_F=100, K=90, T=0.5, r=0.05,
                          market_price=price, q=0.02,
                          option_type="put", model="baw")
        assert result["converged"]
        assert abs(result["iv"] - sigma_true) < 1e-4

    def test_no_solution_in_bounds(self):
        """Price too high for any sigma → Brent fails."""
        r = solve_iv(S_or_F=100, K=100, T=1.0, r=0.05,
                     market_price=150.0, model="baw")
        assert not r["converged"]
        assert "no_solution" in r["error"]
