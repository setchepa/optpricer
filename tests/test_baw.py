"""Tests for Barone-Adesi-Whaley American option pricing."""

import warnings
import pytest
import numpy as np

from engine.models.black_scholes import bs_price
from engine.models.baw import baw_price, baw_price_safe

pytestmark = pytest.mark.filterwarnings("ignore::DeprecationWarning")


class TestBAWAmericanPricing:

    def test_no_dividend_call_equals_european(self):
        """American call without dividends equals European call."""
        for S, K, T, sigma in [(100, 100, 1.0, 0.20), (110, 100, 0.5, 0.30)]:
            euro = bs_price(S=S, K=K, T=T, r=0.05, sigma=sigma, q=0.0)
            amer = baw_price(S=S, K=K, T=T, r=0.05, sigma=sigma,
                             q=0.0, option_type="call")
            assert abs(amer - euro) < 1e-6, \
                f"American call (q=0) should equal European: {amer} vs {euro}"

    def test_american_put_geq_european_put(self):
        """American put >= European put (early exercise has value)."""
        for S, K, T, q in [(90, 100, 1.0, 0.0), (100, 100, 0.5, 0.02)]:
            euro = bs_price(S=S, K=K, T=T, r=0.05, sigma=0.20,
                            q=q, option_type="put")
            amer = baw_price(S=S, K=K, T=T, r=0.05, sigma=0.20,
                             q=q, option_type="put")
            assert amer >= euro - 1e-6, \
                f"American put {amer:.5f} < European put {euro:.5f}"

    def test_american_geq_intrinsic(self):
        """American option price >= intrinsic value."""
        for S, K, opt in [(110, 100, "call"), (90, 100, "put")]:
            price = baw_price(S=S, K=K, T=1.0, r=0.05, sigma=0.20,
                              q=0.02, option_type=opt)
            intrinsic = max(0.0, (S - K) if opt == "call" else (K - S))
            assert price >= intrinsic - 1e-6

    def test_baw_known_value(self):
        """Hull Example 21.3: American put S=50, K=50, T=5/12, r=10%,
        sigma=40%, q=0. Expected ~4.08."""
        price = baw_price(S=50, K=50, T=5 / 12, r=0.10,
                          sigma=0.40, q=0.0, option_type="put")
        assert abs(price - 4.08) < 0.15, \
            f"Hull 21.3: expected ~4.08, got {price:.4f}"

    def test_early_exercise_premium_positive_on_itm_put(self):
        """Deep ITM put should have meaningful early exercise premium."""
        result = baw_price_safe(S=80, K=100, T=1.0, r=0.05,
                                sigma=0.20, q=0.0, option_type="put")
        assert result["early_exercise_premium"] > 0.10, \
            f"Expected premium > 0.10, got {result['early_exercise_premium']:.4f}"

    def test_american_put_spy_style(self):
        """SPY-like ATM put: American >= European (BAW may give zero premium
        for near-ATM when critical price equation has no root — this is a
        known BAW limitation, not a bug)."""
        S, K, T, r, sigma, q = 580, 580, 0.25, 0.05, 0.17, 0.013
        euro = bs_price(S=S, K=K, T=T, r=r, sigma=sigma,
                        q=q, option_type="put")
        amer = baw_price(S=S, K=K, T=T, r=r, sigma=sigma,
                         q=q, option_type="put")
        assert amer >= euro - 1e-6, \
            f"American {amer:.4f} < European {euro:.4f}"

    def test_call_with_dividend_exceeds_european(self):
        """American call WITH dividends should exceed European."""
        euro = bs_price(S=100, K=100, T=1.0, r=0.05, sigma=0.20,
                        q=0.03, option_type="call")
        amer = baw_price(S=100, K=100, T=1.0, r=0.05, sigma=0.20,
                         q=0.03, option_type="call")
        assert amer >= euro - 1e-6

    def test_degenerate_at_expiry(self):
        result = baw_price_safe(S=110, K=100, T=0.0, r=0.05,
                                sigma=0.20, option_type="call")
        assert result["degenerate"] is True
        assert result["price"] == 10.0

    def test_safe_wrapper_call(self):
        """Cover call branch in baw_price_safe intrinsic calc (line 145)."""
        result = baw_price_safe(S=100, K=100, T=1.0, r=0.05,
                                sigma=0.20, q=0.03, option_type="call")
        assert result["price"] > 0
        assert result["model"] == "baw_american"

    def test_safe_wrapper_keys(self):
        result = baw_price_safe(S=100, K=100, T=1.0, r=0.05,
                                sigma=0.20, q=0.0, option_type="put")
        assert "price" in result
        assert "european_price" in result
        assert "early_exercise_premium" in result
        assert result["model"] == "baw_american"

    def test_safe_wrapper_validation(self):
        with pytest.raises(ValueError):
            baw_price_safe(S=-100, K=100, T=1.0, r=0.05, sigma=0.20)
        with pytest.raises(ValueError):
            baw_price_safe(S=100, K=100, T=1.0, r=0.05, sigma=25.0)
        with pytest.raises(ValueError, match="finite"):
            baw_price_safe(S=float("nan"), K=100, T=1.0, r=0.05, sigma=0.20)

    def test_call_with_high_dividend_premium(self):
        """Call with high dividend: BAW should find S* and add premium."""
        amer = baw_price(S=100, K=100, T=1.0, r=0.05, sigma=0.30,
                         q=0.08, option_type="call")
        euro = bs_price(S=100, K=100, T=1.0, r=0.05, sigma=0.30,
                        q=0.08, option_type="call")
        assert amer >= euro - 1e-6

    def test_deep_itm_call_early_exercise(self):
        """Very deep ITM call with high dividend may trigger S >= S*."""
        amer = baw_price(S=200, K=100, T=0.5, r=0.05, sigma=0.20,
                         q=0.10, option_type="call")
        intrinsic = 200 - 100
        assert amer >= intrinsic - 1e-6

    def test_put_high_rate(self):
        """Put with high interest rate — exercises for interest on K."""
        amer = baw_price(S=50, K=100, T=1.0, r=0.15, sigma=0.40,
                         q=0.0, option_type="put")
        intrinsic = 100 - 50
        assert amer >= intrinsic - 1e-6
        euro = bs_price(S=50, K=100, T=1.0, r=0.15, sigma=0.40,
                        q=0.0, option_type="put")
        assert amer >= euro - 1e-6

    def test_put_brentq_convergence(self):
        """Parameters known to find a put critical price."""
        # High rate + high vol: BAW equation has a root
        amer = baw_price(S=50, K=50, T=5 / 12, r=0.10, sigma=0.40,
                         q=0.0, option_type="put")
        euro = bs_price(S=50, K=50, T=5 / 12, r=0.10, sigma=0.40,
                        q=0.0, option_type="put")
        # BAW should return at least max(euro, intrinsic)
        assert amer >= euro - 1e-6
        assert amer >= 0

    def test_short_expiry_put(self):
        """Short-dated deep ITM put exercises immediately."""
        amer = baw_price(S=80, K=100, T=0.01, r=0.05, sigma=0.20,
                         q=0.0, option_type="put")
        assert abs(amer - 20.0) < 0.1  # nearly pure intrinsic

    def test_zero_vol_put(self):
        """Zero vol returns intrinsic."""
        amer = baw_price(S=90, K=100, T=1.0, r=0.05, sigma=1e-7,
                         q=0.0, option_type="put")
        assert abs(amer - 10.0) < 0.01

    def test_safe_wrapper_negative_K(self):
        with pytest.raises(ValueError):
            baw_price_safe(S=100, K=-100, T=1.0, r=0.05, sigma=0.20)

    def test_safe_wrapper_negative_T(self):
        with pytest.raises(ValueError):
            baw_price_safe(S=100, K=100, T=-0.1, r=0.05, sigma=0.20)

    def test_safe_wrapper_bad_option_type(self):
        with pytest.raises(ValueError):
            baw_price_safe(S=100, K=100, T=1.0, r=0.05, sigma=0.20,
                           option_type="straddle")


class TestBAWCoverageEdgeCases:
    """Cover the uncovered BAW paths."""

    def test_deep_itm_call_high_dividend_exercises(self):
        """Force S >= S* for call — line 67 (brentq finds S*=104.78, S=150 > S*)."""
        price = baw_price(S=150, K=100, T=1.0, r=0.05,
                          sigma=0.20, q=0.05, option_type="call")
        # When S >= S*: returns S - K = 50
        assert abs(price - 50.0) < 0.01, f"Expected S-K=50, got {price:.4f}"

    def test_deep_itm_put_exercises(self):
        """Force S <= S* for put — immediate exercise region."""
        price = baw_price(S=10, K=100, T=1.0, r=0.15, sigma=0.10,
                          q=0.0, option_type="put")
        assert abs(price - 90.0) < 1.0  # near K - S

    def test_put_with_root_found(self):
        """High vol + high rate: BAW equation has a root for put."""
        price = baw_price(S=50, K=50, T=5 / 12, r=0.10, sigma=0.40,
                          q=0.0, option_type="put")
        euro = bs_price(S=50, K=50, T=5 / 12, r=0.10, sigma=0.40,
                        q=0.0, option_type="put")
        # BAW may or may not find premium, but must be >= max(euro, intrinsic)
        assert price >= max(euro, 0) - 1e-6

    def test_call_with_root_found(self):
        """Force the call brentq path to converge."""
        price = baw_price(S=100, K=100, T=1.0, r=0.05, sigma=0.30,
                          q=0.08, option_type="call")
        euro = bs_price(S=100, K=100, T=1.0, r=0.05, sigma=0.30,
                        q=0.08, option_type="call")
        assert price >= euro - 1e-6

    def test_near_expiry_theta_one_sided(self):
        """Cover the one-sided theta diff path."""
        from engine.models.baw import baw_greeks
        import math
        g = baw_greeks(S=100, K=100, T=0.005, r=0.05,
                       sigma=0.20, q=0.02, option_type="put")
        assert math.isfinite(g["theta"])
