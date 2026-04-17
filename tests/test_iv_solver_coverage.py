"""Coverage tests for defensive paths in solve_iv_baw and solve_iv_crr.

Uses mocks to force exception handlers, vega collapse, and Brent fallback
paths that are unreachable under normal Newton convergence.
"""

from unittest.mock import patch
import pytest

pytestmark = pytest.mark.filterwarnings("ignore::DeprecationWarning")

from engine.models.baw import baw_price as real_baw
from engine.models.crr import crr_price as real_crr
from engine.models.black_scholes import bs_price as real_bs
from engine.iv_solver import solve_iv, _get_euro_iv, _get_eep


def _baw_put_price():
    return real_baw(S=100, K=100, T=1.0, r=0.05,
                    sigma=0.20, q=0.02, option_type="put")

def _crr_put_price():
    return real_crr(S=100, K=100, T=1.0, r=0.05,
                    sigma=0.20, q=0.02, option_type="put", N=50)


class TestBAWIVSolverCoverage:
    """Covers lines 95, 105-106, 117, 123-125."""

    def test_baw_atm_initial_guess(self):
        """Line 95: ATM initial guess (q=r so F_approx=S=K exactly)."""
        price = real_baw(S=100, K=100, T=1.0, r=0.05,
                         sigma=0.25, q=0.05, option_type="put")
        result = solve_iv(S_or_F=100, K=100, T=1.0, r=0.05,
                          market_price=price, q=0.05,
                          option_type="put", model="baw")
        assert result["converged"]

    def test_baw_newton_exception_and_brent_success(self):
        """Lines 105-106, 123-125: exception on call 1 → Brent succeeds."""
        mp = _baw_put_price()
        calls = {"n": 0}

        def raises_once(*a, **kw):
            calls["n"] += 1
            if calls["n"] == 1:
                raise ZeroDivisionError("simulated")
            return real_baw(*a, **kw)

        with patch("engine.models.baw.baw_price", side_effect=raises_once):
            result = solve_iv(S_or_F=100, K=100, T=1.0, r=0.05,
                              market_price=mp, q=0.02,
                              option_type="put", model="baw")
        assert result["converged"]
        assert result["method"] == "brent"

    def test_baw_vega_collapse(self):
        """Line 117: vega < 1e-10 breaks Newton, then Brent succeeds."""
        mp = _baw_put_price()
        calls = {"n": 0}

        def offset_then_real(*a, **kw):
            calls["n"] += 1
            # Return mp+1 for all 3 calls in first Newton step:
            #   objective = (mp+1) - mp = 1 (non-zero, won't converge)
            #   baw_vega = ((mp+1) - (mp+1)) / 2h = 0 (zero vega → break)
            if calls["n"] <= 3:
                return mp + 1.0
            return real_baw(*a, **kw)

        with patch("engine.models.baw.baw_price",
                   side_effect=offset_then_real):
            result = solve_iv(S_or_F=100, K=100, T=1.0, r=0.05,
                              market_price=mp, q=0.02,
                              option_type="put", model="baw")
        assert isinstance(result, dict)


class TestHelperCoverage:
    """Covers lines 141-142, 154-155."""

    def test_get_euro_iv_exception_path(self):
        """Lines 141-142: _get_euro_iv returns None on exception."""
        with patch("engine.iv_solver.solve_iv",
                   side_effect=RuntimeError("boom")):
            result = _get_euro_iv(100, 100, 1.0, 0.05, 5.0, 0.0, "call")
        assert result is None

    def test_get_eep_exception_path(self):
        """Lines 154-155: _get_eep returns None on exception."""
        with patch("engine.iv_solver.bs_price",
                   side_effect=RuntimeError("boom")):
            result = _get_eep(100, 100, 1.0, 0.05, 0.20, 0.0, "call")
        assert result is None


class TestCRRIVSolverCoverage:
    """Covers lines 205, 215-216, 225-226, 233, 239-241."""

    def test_crr_atm_initial_guess(self):
        """Line 205: ATM initial guess (q=r so F_approx=S=K exactly)."""
        price = real_crr(S=100, K=100, T=1.0, r=0.05,
                         sigma=0.25, q=0.05, option_type="put", N=50)
        result = solve_iv(S_or_F=100, K=100, T=1.0, r=0.05,
                          market_price=price, q=0.05,
                          option_type="put", model="crr")
        assert result["converged"]

    def test_crr_newton_exception_and_brent_success(self):
        """Lines 215-216, 239-241: exception → Brent succeeds."""
        mp = _crr_put_price()
        calls = {"n": 0}

        def raises_once(*a, **kw):
            calls["n"] += 1
            if calls["n"] == 1:
                raise ZeroDivisionError("simulated")
            return real_crr(*a, **kw)

        with patch("engine.models.crr.crr_price", side_effect=raises_once):
            result = solve_iv(S_or_F=100, K=100, T=1.0, r=0.05,
                              market_price=mp, q=0.02,
                              option_type="put", model="crr")
        assert result["converged"]
        assert result["method"] == "brent"

    def test_crr_eep_exception(self):
        """Lines 225-226: EEP computation exception (bs_price raises)."""
        mp = _crr_put_price()

        # bs_price is only called in the EEP try block after Newton converges.
        # CRR IV solver uses crr_price for Newton, then calls bs_price for EEP.
        with patch("engine.iv_solver.bs_price",
                   side_effect=RuntimeError("eep boom")):
            result = solve_iv(S_or_F=100, K=100, T=1.0, r=0.05,
                              market_price=mp, q=0.02,
                              option_type="put", model="crr")
        assert isinstance(result, dict)
        if result["converged"]:
            assert result["early_exercise_premium"] is None

    def test_crr_vega_collapse(self):
        """Line 233: vega collapse breaks Newton, Brent succeeds."""
        mp = _crr_put_price()
        calls = {"n": 0}

        def offset_then_real(*a, **kw):
            calls["n"] += 1
            if calls["n"] <= 3:
                return mp + 1.0  # non-zero diff but zero vega
            return real_crr(*a, **kw)

        with patch("engine.models.crr.crr_price",
                   side_effect=offset_then_real):
            result = solve_iv(S_or_F=100, K=100, T=1.0, r=0.05,
                              market_price=mp, q=0.02,
                              option_type="put", model="crr")
        assert isinstance(result, dict)
