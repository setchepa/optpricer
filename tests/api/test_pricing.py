"""Tests for pricing endpoints."""

import math
import numpy as np
from tests.api.conftest import (free_headers, basic_headers,
                                ATM_BS_CALL, ATM_BS_PUT, ATM_B76, ATM_CRR)


class TestPrice:

    def test_bs_call_200(self, client):
        r = client.post("/price", json=ATM_BS_CALL, headers=basic_headers())
        assert r.status_code == 200
        assert abs(r.json()["price"] - 10.45) < 0.10

    def test_free_can_price_bs(self, client):
        r = client.post("/price", json=ATM_BS_CALL, headers=free_headers())
        assert r.status_code == 200

    def test_free_can_use_b76(self, client):
        # Traction phase: all tiers open
        r = client.post("/price", json=ATM_B76, headers=free_headers())
        assert r.status_code == 200

    def test_basic_can_b76(self, client):
        r = client.post("/price", json=ATM_B76, headers=basic_headers())
        assert r.status_code == 200

    def test_crr_put_premium(self, client):
        r = client.post("/price", json=ATM_CRR, headers=basic_headers())
        assert r.status_code == 200
        d = r.json()
        assert d["price"] > 0
        assert d.get("early_exercise_premium", 0) >= 0

    def test_bounds_check(self, client):
        r = client.post("/price", json=ATM_BS_CALL, headers=basic_headers())
        assert r.json()["bounds_check"]["valid"] is True

    def test_invalid_sigma_422(self, client):
        r = client.post("/price", json={**ATM_BS_CALL, "sigma": -0.1},
                        headers=basic_headers())
        assert r.status_code == 422

    def test_sigma_units_422(self, client):
        r = client.post("/price", json={**ATM_BS_CALL, "sigma": 25.0},
                        headers=basic_headers())
        assert r.status_code == 422

    def test_put_call_parity(self, client):
        call = client.post("/price", json=ATM_BS_CALL,
                           headers=basic_headers()).json()["price"]
        put = client.post("/price", json=ATM_BS_PUT,
                          headers=basic_headers()).json()["price"]
        lhs = call - put
        rhs = 100 - 100 * np.exp(-0.05)
        assert abs(lhs - rhs) < 0.01

    def test_timing_header(self, client):
        r = client.post("/price", json=ATM_BS_CALL, headers=basic_headers())
        assert "X-Response-Time-Ms" in r.headers

    def test_at_expiry(self, client):
        r = client.post("/price", json={**ATM_BS_CALL, "T": 0.0, "S": 110},
                        headers=basic_headers())
        assert r.status_code == 200
        assert abs(r.json()["price"] - 10.0) < 0.01
        assert r.json()["degenerate"] is True


class TestGreeks:

    def test_greeks_basic(self, client):
        r = client.post("/greeks", json=ATM_BS_CALL, headers=basic_headers())
        assert r.status_code == 200
        assert abs(r.json()["delta"] - 0.637) < 0.01

    def test_greeks_free_open(self, client):
        # Traction phase: all tiers open
        r = client.post("/greeks", json=ATM_BS_CALL, headers=free_headers())
        assert r.status_code == 200

    def test_second_order(self, client):
        r = client.post("/greeks", json={**ATM_BS_CALL, "second_order": True},
                        headers=basic_headers())
        d = r.json()
        assert d["vanna"] is not None
        assert d["volga"] is not None

    def test_all_finite(self, client):
        r = client.post("/greeks", json=ATM_BS_CALL, headers=basic_headers())
        for k in ["price", "delta", "gamma", "theta", "vega", "rho"]:
            assert math.isfinite(r.json()[k])

    def test_at_expiry_no_nan(self, client):
        r = client.post("/greeks", json={**ATM_BS_CALL, "T": 0.0, "S": 110},
                        headers=basic_headers())
        for k in ["delta", "gamma", "theta", "vega", "rho"]:
            assert math.isfinite(r.json()[k])


class TestIV:

    def test_round_trip(self, client):
        price = client.post("/price", json=ATM_BS_CALL,
                            headers=basic_headers()).json()["price"]
        r = client.post("/iv", json={
            "model": "bs", "S": 100, "K": 100, "T": 1.0, "r": 0.05,
            "q": 0.0, "market_price": price, "option_type": "call"},
            headers=basic_headers())
        assert r.status_code == 200
        assert r.json()["converged"] is True
        assert abs(r.json()["iv"] - 0.20) < 1e-4

    def test_iv_free_open(self, client):
        # Traction phase: all tiers open
        r = client.post("/iv", json={
            "S": 100, "K": 100, "T": 1.0, "r": 0.05,
            "market_price": 10.0}, headers=free_headers())
        assert r.status_code == 200

    def test_below_intrinsic_200(self, client):
        r = client.post("/iv", json={
            "model": "bs", "S": 200, "K": 100, "T": 1.0, "r": 0.05,
            "q": 0.0, "market_price": 0.01, "option_type": "call"},
            headers=basic_headers())
        assert r.status_code == 200
        assert r.json()["converged"] is False
