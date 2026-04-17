"""Tests for Black-Scholes-Merton model."""

import pytest
import numpy as np

from engine.models.black_scholes import bs_price, bs_price_safe, bs_greeks
from engine.parity import check_pcp_bs


class TestBSPrice:
    """Test BSM pricing against known analytical results."""

    def test_atm_call_benchmark(self):
        """ATM call: S=100, K=100, T=1.0, r=0.05, sigma=0.20, q=0."""
        price = bs_price(100, 100, 1.0, 0.05, 0.20, 0.0, "call")
        assert abs(price - 10.4506) < 0.001

    def test_deep_itm_call(self):
        """Deep ITM call should have high delta and price near intrinsic."""
        result = bs_price_safe(150, 100, 1.0, 0.05, 0.20, 0.0, "call")
        intrinsic = 150 - 100 * np.exp(-0.05)
        assert result["price"] > intrinsic * 0.99

    def test_deep_otm_call(self):
        """Deep OTM call should have very small price."""
        result = bs_price_safe(50, 100, 1.0, 0.05, 0.20, 0.0, "call")
        assert result["price"] < 0.01

    def test_put_call_parity(self):
        """C - P = S*exp(-q*T) - K*exp(-r*T) must hold."""
        S, K, T, r, sigma, q = 100, 95, 0.5, 0.03, 0.25, 0.01
        call = bs_price(S, K, T, r, sigma, q, "call")
        put = bs_price(S, K, T, r, sigma, q, "put")
        result = check_pcp_bs(call, put, S, K, T, r, q)
        assert result["holds"]

    def test_at_expiry_itm(self):
        """At expiry (T=0), ITM call returns intrinsic."""
        result = bs_price_safe(105, 100, 0.0, 0.05, 0.20, 0.0, "call")
        assert abs(result["price"] - 5.0) < 0.01
        assert result["degenerate"] is True

    def test_at_expiry_otm(self):
        """At expiry (T=0), OTM call returns 0."""
        result = bs_price_safe(95, 100, 0.0, 0.05, 0.20, 0.0, "call")
        assert result["price"] == 0.0
        assert result["degenerate"] is True

    def test_zero_vol(self):
        """Zero vol should return approximately intrinsic value."""
        result = bs_price_safe(105, 100, 1.0, 0.05, 1e-7, 0.0, "call")
        intrinsic = 105 - 100 * np.exp(-0.05)
        assert abs(result["price"] - intrinsic) < 0.01
        assert result["degenerate"] is True

    def test_dividend_yield_reduces_call(self):
        """Call with q > 0 should cost less than call with q = 0."""
        call_no_div = bs_price(100, 100, 1.0, 0.05, 0.20, 0.0, "call")
        call_with_div = bs_price(100, 100, 1.0, 0.05, 0.20, 0.03, "call")
        assert call_with_div < call_no_div

    def test_model_label(self):
        """Safe price should report correct model."""
        result = bs_price_safe(100, 100, 1.0, 0.05, 0.20)
        assert result["model"] == "black_scholes_merton"


class TestBSPriceSafeValidation:
    """Test input validation in bs_price_safe."""

    def test_negative_spot(self):
        with pytest.raises(ValueError):
            bs_price_safe(-10, 100, 1.0, 0.05, 0.20)

    def test_negative_strike(self):
        with pytest.raises(ValueError):
            bs_price_safe(100, -100, 1.0, 0.05, 0.20)

    def test_negative_time(self):
        with pytest.raises(ValueError):
            bs_price_safe(100, 100, -0.1, 0.05, 0.20)

    def test_sigma_units_error(self):
        """sigma=25.0 is almost certainly 25% passed as integer."""
        with pytest.raises(ValueError, match="percentage"):
            bs_price_safe(100, 100, 1.0, 0.05, 25.0)

    def test_invalid_option_type(self):
        with pytest.raises(ValueError):
            bs_price_safe(100, 100, 1.0, 0.05, 0.20, option_type="straddle")


class TestBSGreeks:
    """Test BSM Greeks against known analytical values."""

    def test_atm_delta(self):
        g = bs_greeks(100, 100, 1.0, 0.05, 0.20)
        assert abs(g["delta"] - 0.6368) < 0.001

    def test_atm_gamma(self):
        g = bs_greeks(100, 100, 1.0, 0.05, 0.20)
        assert abs(g["gamma"] - 0.0187) < 0.0001

    def test_atm_vega(self):
        """Vega per 1 vol point."""
        g = bs_greeks(100, 100, 1.0, 0.05, 0.20)
        assert abs(g["vega"] - 0.3753) < 0.001

    def test_atm_theta(self):
        """Theta per calendar day."""
        g = bs_greeks(100, 100, 1.0, 0.05, 0.20)
        assert abs(g["theta"] - (-0.0177)) < 0.0002

    def test_deep_itm_delta(self):
        g = bs_greeks(150, 100, 1.0, 0.05, 0.20)
        assert g["delta"] > 0.99

    def test_deep_itm_gamma(self):
        g = bs_greeks(150, 100, 1.0, 0.05, 0.20)
        assert g["gamma"] < 0.005

    def test_deep_otm_delta(self):
        g = bs_greeks(50, 100, 1.0, 0.05, 0.20)
        assert g["delta"] < 0.01

    def test_put_delta_negative(self):
        g = bs_greeks(100, 100, 1.0, 0.05, 0.20, option_type="put")
        assert g["delta"] < 0

    def test_second_order_greeks(self):
        g = bs_greeks(100, 100, 1.0, 0.05, 0.20, second_order=True)
        assert "vanna" in g
        assert "volga" in g
        assert "charm" in g

    def test_no_second_order_by_default(self):
        g = bs_greeks(100, 100, 1.0, 0.05, 0.20)
        assert "vanna" not in g

    def test_price_included(self):
        g = bs_greeks(100, 100, 1.0, 0.05, 0.20)
        assert abs(g["price"] - 10.4506) < 0.001
        assert g["model"] == "black_scholes_merton"
