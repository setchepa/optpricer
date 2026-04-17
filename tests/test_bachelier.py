"""Tests for Bachelier (normal) model."""

import pytest
import numpy as np

from engine.models.bachelier import bachelier_price, bachelier_price_safe, bachelier_greeks
from engine.parity import check_pcp_bachelier


class TestBachelierPrice:

    def test_atm_benchmark(self):
        """ATM: F=100, K=100, T=1.0, r=0.0, sigma_n=20.0.
        Bachelier ATM approx sigma_n * sqrt(T) * exp(-r*T) / sqrt(2*pi).
        """
        price = bachelier_price(100, 100, 1.0, 0.0, 20.0, "call")
        expected = 20.0 / np.sqrt(2 * np.pi)  # ~7.9788
        assert abs(price - expected) < 0.01

    def test_negative_forward(self):
        """Negative forward should not raise — this is the point of Bachelier."""
        price = bachelier_price(-5, 0, 0.5, 0.0, 10.0, "call")
        assert np.isfinite(price)
        assert price >= 0

    def test_negative_strike(self):
        """Negative strike should produce valid price."""
        price = bachelier_price(0, -10, 1.0, 0.0, 5.0, "put")
        assert np.isfinite(price)
        assert price >= 0

    def test_put_call_parity(self):
        """C - P = exp(-r*T)*(F-K)."""
        F, K, T, r, sigma_n = 100, 95, 0.5, 0.02, 15.0
        call = bachelier_price(F, K, T, r, sigma_n, "call")
        put = bachelier_price(F, K, T, r, sigma_n, "put")
        result = check_pcp_bachelier(call, put, F, K, T, r)
        assert result["holds"]

    def test_model_label(self):
        result = bachelier_price_safe(100, 100, 1.0, 0.0, 20.0)
        assert result["model"] == "bachelier_normal"


class TestBachelierSafeValidation:

    def test_negative_sigma(self):
        with pytest.raises(ValueError):
            bachelier_price_safe(100, 100, 1.0, 0.0, -5.0)

    def test_negative_time(self):
        with pytest.raises(ValueError):
            bachelier_price_safe(100, 100, -1.0, 0.0, 20.0)

    def test_allows_negative_F_and_K(self):
        """F and K can be negative — no ValueError."""
        result = bachelier_price_safe(-5, -10, 1.0, 0.0, 10.0)
        assert "price" in result


class TestBachelierGreeks:

    def test_greeks_keys(self):
        g = bachelier_greeks(100, 100, 1.0, 0.0, 20.0)
        for key in ("price", "delta", "gamma", "theta", "vega"):
            assert key in g

    def test_atm_delta_approx_half(self):
        """ATM Bachelier delta with r=0 should be ~0.5."""
        g = bachelier_greeks(100, 100, 1.0, 0.0, 20.0)
        assert abs(g["delta"] - 0.5) < 0.01

    def test_put_delta_negative(self):
        g = bachelier_greeks(100, 100, 1.0, 0.0, 20.0, option_type="put")
        assert g["delta"] < 0
