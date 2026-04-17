"""Tests for Black 76 model."""

import pytest
import numpy as np

from engine.models.black76 import b76_price, b76_price_safe, b76_greeks
from engine.models.black_scholes import bs_price
from engine.parity import check_pcp_b76


class TestB76Price:
    """Test Black 76 pricing."""

    def test_atm_futures_call(self):
        """ATM futures call: F=100, K=100, T=1.0, r=0.05, sigma=0.20."""
        price = b76_price(100, 100, 1.0, 0.05, 0.20, "call")
        # 7.9656 is the r=0 value; with r=0.05 discounting gives ~7.577
        assert abs(price - 7.5771) < 0.001

    def test_b76_less_than_bs_atm(self):
        """B76 ATM call should be less than BS ATM call (no carry)."""
        b76 = b76_price(100, 100, 1.0, 0.05, 0.20, "call")
        bs = bs_price(100, 100, 1.0, 0.05, 0.20, 0.0, "call")
        assert b76 < bs

    def test_put_call_parity(self):
        """C - P = exp(-r*T)*(F-K)."""
        F, K, T, r, sigma = 105, 100, 0.5, 0.03, 0.25
        call = b76_price(F, K, T, r, sigma, "call")
        put = b76_price(F, K, T, r, sigma, "put")
        result = check_pcp_b76(call, put, F, K, T, r)
        assert result["holds"]

    def test_relation_to_bs(self):
        """B76 price should equal BS price when F = S*exp((r-q)*T) with q=0."""
        S, K, T, r, sigma = 100, 100, 1.0, 0.05, 0.20
        F = S * np.exp(r * T)
        b76 = b76_price(F, K, T, r, sigma, "call")
        bs = bs_price(S, K, T, r, sigma, 0.0, "call")
        assert abs(b76 - bs) < 0.0001

    def test_model_label(self):
        result = b76_price_safe(100, 100, 1.0, 0.05, 0.20)
        assert result["model"] == "black_76"


class TestB76SafeValidation:

    def test_negative_futures(self):
        with pytest.raises(ValueError):
            b76_price_safe(-100, 100, 1.0, 0.05, 0.20)

    def test_degenerate_at_expiry(self):
        result = b76_price_safe(105, 100, 0.0, 0.05, 0.20, "call")
        assert result["degenerate"] is True
        assert result["price"] == 5.0


class TestB76Greeks:

    def test_atm_greeks_keys(self):
        g = b76_greeks(100, 100, 1.0, 0.05, 0.20)
        for key in ("price", "delta", "gamma", "theta", "vega", "rho"):
            assert key in g

    def test_rho_formula(self):
        """Rho for B76 should equal -T * price / 100."""
        F, K, T, r, sigma = 100, 100, 1.0, 0.05, 0.20
        g = b76_greeks(F, K, T, r, sigma)
        expected_rho = -T * b76_price(F, K, T, r, sigma) / 100.0
        assert abs(g["rho"] - round(expected_rho, 8)) < 1e-8

    def test_put_delta_negative(self):
        g = b76_greeks(100, 100, 1.0, 0.05, 0.20, option_type="put")
        assert g["delta"] < 0
