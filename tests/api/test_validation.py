"""API validation, model routing, and middleware tests."""

from tests.api.conftest import (ATM_BS_CALL, ATM_B76,
                                basic_headers, pro_headers)


class TestOpenAccess:
    """The OSS build has no auth/tier gating — every endpoint is open."""

    def test_price_no_auth_header(self, client):
        r = client.post("/price", json=ATM_BS_CALL)
        assert r.status_code == 200

    def test_greeks_no_auth_header(self, client):
        r = client.post("/greeks", json=ATM_BS_CALL)
        assert r.status_code == 200

    def test_price_b76_no_auth_header(self, client):
        r = client.post("/price", json=ATM_B76)
        assert r.status_code == 200

    def test_batch_no_auth_header(self, client):
        r = client.post("/greeks/batch", json={
            "model": "bs", "contracts": [
                {"S": 100, "K": K, "T": 1.0, "r": 0.05, "sigma": 0.20,
                 "q": 0.0} for K in [95, 100, 105]]})
        assert r.status_code == 200

    def test_unknown_header_ignored(self, client):
        # Legacy tier headers are tolerated (ignored) not rejected.
        headers = {"X-API-Tier": "whatever", "X-RapidAPI-Subscription": "FOO"}
        r = client.post("/greeks", json=ATM_BS_CALL, headers=headers)
        assert r.status_code == 200


class TestTimingMiddleware:

    def test_timing_header_present(self, client):
        endpoints = [
            ("GET", "/health", None, {}),
            ("GET", "/info", None, {}),
            ("POST", "/price", ATM_BS_CALL, basic_headers()),
            ("POST", "/greeks", ATM_BS_CALL, basic_headers()),
        ]
        for method, path, body, headers in endpoints:
            if method == "GET":
                r = client.get(path)
            else:
                r = client.post(path, json=body, headers=headers)
            assert "X-Response-Time-Ms" in r.headers
            assert float(r.headers["X-Response-Time-Ms"]) >= 0


class TestModelRoutes:

    def test_b76_price(self, client):
        body = {"model": "black76", "S": 100, "K": 100, "T": 1.0,
                "r": 0.05, "sigma": 0.20, "option_type": "call"}
        r = client.post("/price", json=body, headers=basic_headers())
        assert r.status_code == 200
        assert r.json()["model"] == "black_76"

    def test_bachelier_price(self, client):
        body = {"model": "bachelier", "S": 100, "K": 100, "T": 1.0,
                "r": 0.0, "sigma": 20.0, "option_type": "call"}
        r = client.post("/price", json=body, headers=basic_headers())
        assert r.status_code == 200
        assert "bachelier" in r.json()["model"].lower()

    def test_b76_greeks(self, client):
        body = {"model": "black76", "S": 100, "K": 100, "T": 1.0,
                "r": 0.05, "sigma": 0.20, "option_type": "call"}
        r = client.post("/greeks", json=body, headers=basic_headers())
        assert r.status_code == 200

    def test_bachelier_greeks(self, client):
        body = {"model": "bachelier", "S": 100, "K": 100, "T": 1.0,
                "r": 0.0, "sigma": 19.0, "option_type": "call"}
        r = client.post("/greeks", json=body, headers=basic_headers())
        assert r.status_code == 200

    def test_crr_greeks(self, client):
        body = {"model": "crr", "S": 100, "K": 100, "T": 1.0,
                "r": 0.05, "sigma": 0.20, "q": 0.02,
                "option_type": "put", "N": 50}
        r = client.post("/greeks", json=body, headers=basic_headers())
        assert r.status_code == 200
        assert -1 < r.json()["delta"] < 0

    def test_b76_iv(self, client):
        from engine.models.black76 import b76_price
        p = b76_price(F=100, K=100, T=1.0, r=0.05, sigma=0.25)
        body = {"model": "black76", "S": 100, "K": 100, "T": 1.0,
                "r": 0.05, "q": 0.0, "market_price": p, "option_type": "call"}
        r = client.post("/iv", json=body, headers=basic_headers())
        assert r.status_code == 200
        assert r.json()["converged"] is True

    def test_crr_iv(self, client):
        from engine.models.crr import crr_price
        p = crr_price(S=100, K=100, T=1.0, r=0.05, sigma=0.20,
                      q=0.02, option_type="put", N=50)
        body = {"model": "crr", "S": 100, "K": 100, "T": 1.0, "r": 0.05,
                "q": 0.02, "market_price": p, "option_type": "put", "N": 50}
        r = client.post("/iv", json=body, headers=basic_headers())
        assert r.status_code == 200
        assert r.json()["converged"] is True


class TestBatchModelRoutes:

    def test_b76_batch(self, client):
        contracts = [{"S": 100, "K": K, "T": 1.0, "r": 0.05, "sigma": 0.20,
                      "q": 0.0, "option_type": "call"}
                     for K in [95, 100, 105]]
        r = client.post("/greeks/batch",
                        json={"model": "black76", "contracts": contracts},
                        headers=pro_headers())
        assert r.status_code == 200
        assert r.json()["count"] == 3

    def test_bachelier_batch(self, client):
        contracts = [{"S": 100, "K": K, "T": 1.0, "r": 0.0, "sigma": 19.0,
                      "q": 0.0, "option_type": "call"}
                     for K in [95, 100, 105]]
        r = client.post("/greeks/batch",
                        json={"model": "bachelier", "contracts": contracts},
                        headers=pro_headers())
        assert r.status_code == 200

    def test_crr_batch_n_cap(self, client):
        contracts = [{"S": 100, "K": 100, "T": 1.0, "r": 0.05,
                      "sigma": 0.20, "q": 0.02, "option_type": "put"}]
        r = client.post("/greeks/batch",
                        json={"model": "crr", "contracts": contracts, "N": 150},
                        headers=pro_headers())
        assert r.status_code == 200

    def test_iv_batch_b76(self, client):
        from engine.models.black76 import b76_price
        contracts = [{"S": 100, "K": K, "T": 1.0, "r": 0.05, "q": 0.0,
                      "market_price": b76_price(100, K, 1.0, 0.05, 0.20),
                      "option_type": "call" if K >= 100 else "put"}
                     for K in [95, 100, 105]]
        r = client.post("/iv/batch",
                        json={"model": "black76", "contracts": contracts},
                        headers=pro_headers())
        assert r.status_code == 200
        assert r.json()["converged_count"] == 3

    def test_iv_batch_crr(self, client):
        from engine.models.crr import crr_price
        p = crr_price(S=100, K=100, T=1.0, r=0.05, sigma=0.20,
                      q=0.02, option_type="put", N=50)
        r = client.post("/iv/batch", json={
            "model": "crr", "N": 50,
            "contracts": [{"S": 100, "K": 100, "T": 1.0, "r": 0.05,
                           "q": 0.02, "market_price": p,
                           "option_type": "put"}]},
            headers=pro_headers())
        assert r.status_code == 200
        assert r.json()["converged_count"] == 1
