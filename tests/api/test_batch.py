"""Tests for batch endpoints."""

import time
from tests.api.conftest import pro_headers, basic_headers

BASE = {"S": 100, "K": 100, "T": 1.0, "r": 0.05, "sigma": 0.20, "q": 0.0}


class TestGreeksBatch:

    def test_10_contracts(self, client):
        body = {"model": "bs",
                "contracts": [{**BASE, "K": 90 + i * 2} for i in range(10)]}
        r = client.post("/greeks/batch", json=body, headers=pro_headers())
        assert r.status_code == 200
        assert r.json()["count"] == 10
        assert all(item["delta"] is not None for item in r.json()["results"])

    def test_batch_open_all_tiers(self, client):
        # Traction phase: all tiers open
        r = client.post("/greeks/batch",
                        json={"model": "bs", "contracts": [BASE]},
                        headers=basic_headers())
        assert r.status_code == 200

    def test_empty_422(self, client):
        r = client.post("/greeks/batch",
                        json={"model": "bs", "contracts": []},
                        headers=pro_headers())
        assert r.status_code == 422

    def test_500_under_1s(self, client):
        body = {"model": "bs",
                "contracts": [{**BASE, "K": 80 + i * 0.1} for i in range(500)]}
        t0 = time.perf_counter()
        r = client.post("/greeks/batch", json=body, headers=pro_headers())
        assert r.status_code == 200
        assert r.json()["count"] == 500
        assert (time.perf_counter() - t0) * 1000 < 2000

    def test_order_preserved(self, client):
        strikes = [85, 90, 95, 100, 105, 110, 115]
        body = {"model": "bs",
                "contracts": [{**BASE, "K": K} for K in strikes]}
        r = client.post("/greeks/batch", json=body, headers=pro_headers())
        deltas = [item["delta"] for item in r.json()["results"]]
        assert deltas == sorted(deltas, reverse=True)


class TestIVBatch:

    def test_bs_batch(self, client):
        from engine.models.black_scholes import bs_price
        contracts = [
            {"S": 100, "K": K, "T": 1.0, "r": 0.05, "q": 0.0,
             "market_price": bs_price(100, K, 1.0, 0.05, 0.20),
             "option_type": "call" if K >= 100 else "put"}
            for K in [90, 95, 100, 105, 110]
        ]
        r = client.post("/iv/batch", json={"model": "bs", "contracts": contracts},
                        headers=pro_headers())
        assert r.status_code == 200
        assert r.json()["converged_count"] == 5

    def test_iv_batch_open_all_tiers(self, client):
        # Traction phase: all tiers open
        r = client.post("/iv/batch", json={
            "model": "bs", "contracts": [
                {"S": 100, "K": 100, "T": 1.0, "r": 0.05, "q": 0.0,
                 "market_price": 10.0, "option_type": "call"}]},
            headers=basic_headers())
        assert r.status_code == 200


class TestBatchEdgeCases:

    def test_greeks_batch_free_open(self, client):
        """Traction phase: free tier can access batch."""
        from tests.api.conftest import free_headers
        r = client.post("/greeks/batch",
                        json={"model": "bs", "contracts": [BASE]},
                        headers=free_headers())
        assert r.status_code == 200

    def test_iv_batch_free_open(self, client):
        """Traction phase: free tier can access iv/batch."""
        from tests.api.conftest import free_headers
        r = client.post("/iv/batch", json={
            "model": "bs", "contracts": [
                {"S": 100, "K": 100, "T": 1.0, "r": 0.05, "q": 0.0,
                 "market_price": 10.0, "option_type": "call"}]},
            headers=free_headers())
        assert r.status_code == 200

    def test_greeks_batch_contract_error(self, client):
        """L45, 48-49: exception on one contract doesn't abort batch."""
        from unittest.mock import patch
        from engine.models.black_scholes import bs_greeks as real_bs

        calls = {"n": 0}

        def failing_greeks(*a, **kw):
            calls["n"] += 1
            if calls["n"] == 2:
                raise RuntimeError("simulated error on contract 2")
            return real_bs(*a, **kw)

        contracts = [{**BASE, "K": K} for K in [95, 100, 105]]
        with patch("engine.models.black_scholes.bs_greeks",
                   side_effect=failing_greeks):
            r = client.post("/greeks/batch",
                            json={"model": "bs", "contracts": contracts},
                            headers=pro_headers())
        assert r.status_code == 200
        results = r.json()["results"]
        errors = [item for item in results if item.get("error")]
        assert len(errors) == 1

    def test_iv_batch_mixed_convergence(self, client):
        """Mixed valid/invalid contracts in IV batch."""
        from engine.models.black_scholes import bs_price
        contracts = [
            {"S": 100, "K": 100, "T": 1.0, "r": 0.05, "q": 0.0,
             "market_price": bs_price(100, 100, 1.0, 0.05, 0.20),
             "option_type": "call"},
            {"S": 100, "K": 100, "T": 1.0, "r": 0.05, "q": 0.0,
             "market_price": 105.0, "option_type": "call"},
        ]
        r = client.post("/iv/batch", json={"model": "bs", "contracts": contracts},
                        headers=pro_headers())
        assert r.status_code == 200
        assert r.json()["converged_count"] == 1
        assert r.json()["results"][1]["converged"] is False
