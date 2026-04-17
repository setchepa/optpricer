"""Tests for the unified Greeks dispatcher."""

from engine.greeks import compute_greeks


class TestGreeksDispatcher:

    def test_bs_dispatch(self):
        g = compute_greeks("bs", S=100, K=100, T=1.0, r=0.05, sigma=0.20)
        assert g["model"] == "black_scholes_merton"
        assert "delta" in g

    def test_b76_dispatch(self):
        g = compute_greeks("black76", F=100, K=100, T=1.0, r=0.05, sigma=0.20)
        assert g["model"] == "black_76"
        assert "delta" in g

    def test_bachelier_dispatch(self):
        g = compute_greeks("bachelier", F=100, K=100, T=1.0, r=0.0, sigma_n=20.0)
        assert g["model"] == "bachelier_normal"
        assert "delta" in g

    def test_unknown_model(self):
        import pytest
        with pytest.raises(ValueError):
            compute_greeks("sabr", S=100, K=100, T=1.0, r=0.05, sigma=0.20)
