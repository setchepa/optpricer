"""Tests for no-arbitrage bounds validation."""

import math
import numpy as np
import pytest

from engine.models.black_scholes import bs_price_safe, bs_greeks
from engine.models.bachelier import bachelier_price
from engine.bounds import check_bounds, check_bounds_bachelier, check_greeks_bounds
from engine import dispatcher


class TestArbitrageBounds:

    # ── Non-negativity ──────────────────────────────────────────────────
    def test_all_prices_non_negative_bs(self):
        """BS prices must never be negative across a wide parameter sweep."""
        for S in [50, 100, 200]:
            for K in [50, 100, 150]:
                for T in [0.1, 0.5, 1.0, 2.0]:
                    for sigma in [0.10, 0.30, 0.80]:
                        for option_type in ["call", "put"]:
                            result = bs_price_safe(S=S, K=K, T=T,
                                r=0.05, sigma=sigma, option_type=option_type)
                            assert result["price"] >= -1e-8, \
                                f"{option_type} price negative: " \
                                f"S={S},K={K},T={T},sigma={sigma}"

    # ── Upper bounds ────────────────────────────────────────────────────
    def test_call_below_spot(self):
        """Call price <= S*exp(-q*T) for all params."""
        for S, K, T, sigma, q in [
            (100, 100, 1.0, 0.20, 0.0),
            (100,  50, 2.0, 0.50, 0.03),
            (100, 200, 0.5, 0.10, 0.0),
        ]:
            call = bs_price_safe(S=S, K=K, T=T, r=0.05,
                                 sigma=sigma, q=q, option_type="call")["price"]
            upper = S * np.exp(-q * T)
            assert call <= upper + 1e-8, \
                f"Call {call:.6f} exceeds upper bound {upper:.6f}"

    def test_put_below_pv_strike(self):
        """Put price <= K*exp(-r*T) for all params."""
        for S, K, T, sigma in [
            (100, 100, 1.0, 0.20),
            ( 50, 100, 2.0, 0.50),
            (200, 100, 0.5, 0.10),
        ]:
            put = bs_price_safe(S=S, K=K, T=T, r=0.05,
                                sigma=sigma, option_type="put")["price"]
            upper = K * np.exp(-0.05 * T)
            assert put <= upper + 1e-8, \
                f"Put {put:.6f} exceeds PV(K) = {upper:.6f}"

    # ── Lower bounds ────────────────────────────────────────────────────
    def test_call_above_intrinsic(self):
        """Call price >= max(0, S*exp(-q*T) - K*exp(-r*T))."""
        params_list = [
            {"S": 110, "K": 100, "T": 1.0, "sigma": 0.20, "q": 0.0},
            {"S": 100, "K": 100, "T": 1.0, "sigma": 0.20, "q": 0.02},
            {"S":  90, "K": 100, "T": 1.0, "sigma": 0.20, "q": 0.0},
        ]
        for p in params_list:
            call = bs_price_safe(option_type="call", r=0.05, **p)["price"]
            lower = max(0.0, p["S"] * np.exp(-p["q"] * p["T"])
                            - p["K"] * np.exp(-0.05 * p["T"]))
            assert call >= lower - 1e-8, \
                f"Call {call:.6f} below lower bound {lower:.6f}"

    def test_put_above_intrinsic(self):
        """Put price >= max(0, K*exp(-r*T) - S*exp(-q*T))."""
        params_list = [
            {"S":  90, "K": 100, "T": 1.0, "sigma": 0.20, "q": 0.0},
            {"S": 100, "K": 100, "T": 1.0, "sigma": 0.20, "q": 0.02},
            {"S": 110, "K": 100, "T": 1.0, "sigma": 0.20, "q": 0.0},
        ]
        for p in params_list:
            put = bs_price_safe(option_type="put", r=0.05, **p)["price"]
            lower = max(0.0, p["K"] * np.exp(-0.05 * p["T"])
                            - p["S"] * np.exp(-p["q"] * p["T"]))
            assert put >= lower - 1e-8, \
                f"Put {put:.6f} below lower bound {lower:.6f}"

    # ── Greeks sign constraints ──────────────────────────────────────────
    def test_greeks_signs_bs(self):
        """Delta, gamma, vega must satisfy their sign constraints."""
        param_sets = [
            {"S": 100, "K": 100, "T": 1.0, "r": 0.05, "sigma": 0.20, "q": 0.0},
            {"S": 100, "K": 120, "T": 0.5, "r": 0.03, "sigma": 0.25, "q": 0.02},
            {"S": 100, "K":  80, "T": 2.0, "r": 0.04, "sigma": 0.15, "q": 0.01},
            {"S": 100, "K": 100, "T": 0.05, "r": 0.05, "sigma": 0.30, "q": 0.0},
        ]
        for p in param_sets:
            for option_type in ["call", "put"]:
                g = bs_greeks(option_type=option_type, **p)
                check = check_greeks_bounds(g, option_type)
                assert check["valid"], \
                    f"{option_type} {p}: {check['violations']}"
                for key, val in g.items():
                    if isinstance(val, float):
                        assert math.isfinite(val), \
                            f"{option_type} {key} is not finite: {val}"

    # ── Dispatcher integration ───────────────────────────────────────────
    def test_dispatcher_includes_bounds_check(self):
        """dispatcher.price() must return a bounds_check field."""
        result = dispatcher.price({
            "model": "bs", "S": 100, "K": 100, "T": 1.0,
            "r": 0.05, "sigma": 0.20, "option_type": "call"
        })
        assert "bounds_check" in result
        assert result["bounds_check"]["valid"] is True
        assert result["bounds_check"]["violations"] == []

    def test_dispatcher_greeks_includes_greeks_check(self):
        """dispatcher.greeks() must return a greeks_check field."""
        result = dispatcher.greeks({
            "model": "bs", "S": 100, "K": 100, "T": 1.0,
            "r": 0.05, "sigma": 0.20, "option_type": "call"
        })
        assert "greeks_check" in result
        assert result["greeks_check"]["valid"] is True

    def test_bounds_check_all_three_models(self):
        """bounds_check must appear and pass for all models."""
        test_cases = [
            {"model": "bs", "S": 100, "K": 100, "T": 1.0,
             "r": 0.05, "sigma": 0.20, "option_type": "call"},
            {"model": "black76", "F": 100, "K": 100, "T": 1.0,
             "r": 0.05, "sigma": 0.20, "option_type": "call"},
            {"model": "bachelier", "F": 100, "K": 100, "T": 1.0,
             "r": 0.0, "sigma_n": 20.0, "option_type": "call"},
        ]
        for params in test_cases:
            result = dispatcher.price(params)
            assert "bounds_check" in result
            assert result["bounds_check"]["valid"], \
                f"Bounds violation for {params['model']}: " \
                f"{result['bounds_check']['violations']}"


class TestCheckBoundsUnit:
    """Direct unit tests for check_bounds function."""

    def test_valid_call(self):
        r = check_bounds(10.0, S=100, K=100, T=1.0, r=0.05, q=0.0, option_type="call")
        assert r["valid"]
        assert r["violations"] == []

    def test_valid_put(self):
        r = check_bounds(5.0, S=100, K=100, T=1.0, r=0.05, q=0.0, option_type="put")
        assert r["valid"]

    def test_negative_price(self):
        r = check_bounds(-1.0, S=100, K=100, T=1.0, r=0.05, q=0.0, option_type="call")
        assert not r["valid"]
        assert any("negative" in v for v in r["violations"])

    def test_call_exceeds_spot(self):
        r = check_bounds(110.0, S=100, K=100, T=1.0, r=0.05, q=0.0, option_type="call")
        assert not r["valid"]
        assert any("exceeds" in v for v in r["violations"])

    def test_put_exceeds_pv_strike(self):
        r = check_bounds(200.0, S=100, K=100, T=1.0, r=0.05, q=0.0, option_type="put")
        assert not r["valid"]
        assert any("exceeds" in v for v in r["violations"])

    def test_call_below_lower_bound(self):
        # For deep ITM call: lower bound = S*exp(-qT) - K*exp(-rT)
        # S=200, K=100, lower ≈ 200 - 95.12 = 104.88
        r = check_bounds(50.0, S=200, K=100, T=1.0, r=0.05, q=0.0, option_type="call")
        assert not r["valid"]
        assert any("below" in v for v in r["violations"])

    def test_put_below_lower_bound(self):
        # For deep ITM put: lower bound = K*exp(-rT) - S*exp(-qT)
        # K=200, S=100, lower ≈ 190.10 - 100 = 90.10
        r = check_bounds(50.0, S=100, K=200, T=1.0, r=0.05, q=0.0, option_type="put")
        assert not r["valid"]
        assert any("below" in v for v in r["violations"])

    def test_bounds_dict_has_keys(self):
        r = check_bounds(10.0, S=100, K=100, T=1.0, r=0.05, q=0.0, option_type="call")
        assert "upper_call" in r["bounds"]
        assert "lower_call" in r["bounds"]
        assert "lower_non_negative" in r["bounds"]

        r = check_bounds(10.0, S=100, K=100, T=1.0, r=0.05, q=0.0, option_type="put")
        assert "upper_put" in r["bounds"]
        assert "lower_put" in r["bounds"]


class TestCheckGreeksBoundsUnit:
    """Direct unit tests for check_greeks_bounds function."""

    def test_valid_call_greeks(self):
        g = {"delta": 0.5, "gamma": 0.02, "vega": 0.3}
        r = check_greeks_bounds(g, "call")
        assert r["valid"]

    def test_valid_put_greeks(self):
        g = {"delta": -0.5, "gamma": 0.02, "vega": 0.3}
        r = check_greeks_bounds(g, "put")
        assert r["valid"]

    def test_call_delta_out_of_range(self):
        g = {"delta": 1.5, "gamma": 0.02, "vega": 0.3}
        r = check_greeks_bounds(g, "call")
        assert not r["valid"]

    def test_put_delta_out_of_range(self):
        g = {"delta": 0.5, "gamma": 0.02, "vega": 0.3}
        r = check_greeks_bounds(g, "put")
        assert not r["valid"]

    def test_negative_gamma(self):
        g = {"delta": 0.5, "gamma": -0.01, "vega": 0.3}
        r = check_greeks_bounds(g, "call")
        assert not r["valid"]

    def test_negative_vega(self):
        g = {"delta": 0.5, "gamma": 0.02, "vega": -0.01}
        r = check_greeks_bounds(g, "call")
        assert not r["valid"]

    def test_missing_greeks_ok(self):
        """Missing keys should not cause violations."""
        r = check_greeks_bounds({}, "call")
        assert r["valid"]


class TestBachelierBounds:

    def test_bachelier_negative_forward_call_valid(self):
        """Call on negative forward must pass bounds check."""
        price = bachelier_price(F=-5, K=0, T=0.5, r=0.0, sigma_n=10.0,
                                option_type="call")
        result = check_bounds_bachelier(price=price, F=-5, K=0,
                                        T=0.5, r=0.0, option_type="call")
        assert result["valid"], f"Violations: {result['violations']}"

    def test_bachelier_negative_forward_put_valid(self):
        price = bachelier_price(F=-5, K=0, T=0.5, r=0.0, sigma_n=10.0,
                                option_type="put")
        result = check_bounds_bachelier(price=price, F=-5, K=0,
                                        T=0.5, r=0.0, option_type="put")
        assert result["valid"], f"Violations: {result['violations']}"

    def test_bachelier_price_below_intrinsic_caught(self):
        """Price below (F-K)*exp(-rT) should be flagged."""
        F, K, T, r = 110, 100, 1.0, 0.05
        intrinsic = (F - K) * np.exp(-r * T)
        bad_price = intrinsic * 0.5
        result = check_bounds_bachelier(price=bad_price, F=F, K=K,
                                        T=T, r=r, option_type="call")
        assert not result["valid"]
        assert len(result["violations"]) > 0

    def test_bachelier_negative_price_caught(self):
        result = check_bounds_bachelier(price=-1.0, F=100, K=100,
                                        T=1.0, r=0.0, option_type="call")
        assert not result["valid"]

    def test_bachelier_put_below_intrinsic(self):
        F, K, T, r = 90, 100, 1.0, 0.05
        intrinsic = (K - F) * np.exp(-r * T)
        bad_price = intrinsic * 0.5
        result = check_bounds_bachelier(price=bad_price, F=F, K=K,
                                        T=T, r=r, option_type="put")
        assert not result["valid"]

    def test_dispatcher_bachelier_uses_correct_bounds(self):
        """Dispatcher must not call BS bounds function for Bachelier model."""
        result = dispatcher.price({
            "model": "bachelier", "F": 100, "K": 100, "T": 1.0,
            "r": 0.0, "sigma_n": 20.0, "option_type": "call"
        })
        assert "bounds_check" in result
        assert result["bounds_check"]["valid"] is True
        # Bachelier bounds should have lower_call, NOT upper_call
        bounds = result["bounds_check"]["bounds"]
        assert "upper_call" not in bounds
        assert "lower_call" in bounds

    def test_dispatcher_bachelier_negative_forward(self):
        """Dispatcher with negative F must use Bachelier bounds."""
        result = dispatcher.price({
            "model": "bachelier", "F": -5, "K": 0, "T": 0.5,
            "r": 0.0, "sigma_n": 10.0, "option_type": "call"
        })
        assert result["bounds_check"]["valid"]


class TestThetaBounds:

    def test_call_theta_always_negative_bs(self):
        """European call theta must be negative under BS."""
        param_sets = [
            {"S": 100, "K": 100, "T": 1.0, "r": 0.05, "sigma": 0.20},
            {"S": 100, "K": 120, "T": 0.5, "r": 0.03, "sigma": 0.25},
            {"S": 100, "K": 80, "T": 2.0, "r": 0.04, "sigma": 0.15},
            {"S": 100, "K": 100, "T": 0.05, "r": 0.05, "sigma": 0.30},
        ]
        for p in param_sets:
            g = bs_greeks(option_type="call", q=0.0, **p)
            assert g["theta"] < 0, \
                f"Call theta positive: {g['theta']:.6f} at {p}"

    def test_put_theta_negative_otm_and_atm(self):
        """OTM and ATM puts also have negative theta."""
        # ATM and slightly OTM puts — avoid deep ITM where positive theta is valid
        for K in [100, 90, 80]:
            g = bs_greeks(S=100, K=K, T=1.0, r=0.05,
                          sigma=0.20, q=0.0, option_type="put")
            assert g["theta"] < 0, \
                f"OTM/ATM put theta positive: {g['theta']:.6f} at K={K}"

    def test_deep_itm_put_theta_documented_exception(self):
        """Deep ITM put with high rates CAN have positive theta."""
        g = bs_greeks(S=50, K=100, T=1.0, r=0.15,
                      sigma=0.05, q=0.0, option_type="put")
        check = check_greeks_bounds(g, "put")
        if g["theta"] > 0:
            if g["theta"] > 0.10:
                assert not check["valid"], \
                    "Large positive put theta should be flagged"

    def test_greeks_check_catches_positive_call_theta(self):
        """Simulate a formula bug returning positive call theta."""
        fake_greeks = {
            "price": 10.0, "delta": 0.6, "gamma": 0.02,
            "theta": 0.05, "vega": 0.38, "rho": 0.50,
        }
        check = check_greeks_bounds(fake_greeks, "call")
        assert not check["valid"]
        assert any("theta" in v for v in check["violations"])

    def test_greeks_check_catches_large_positive_put_theta(self):
        """Covers bounds.py:161 — put theta > 0.10 is flagged."""
        fake_greeks = {
            "price": 5.0, "delta": -0.9, "gamma": 0.01,
            "theta": 0.15, "vega": 0.20, "rho": -0.40,
        }
        check = check_greeks_bounds(fake_greeks, "put")
        assert not check["valid"]
        assert any("theta" in v and "0.10" in v for v in check["violations"])
