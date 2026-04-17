"""Error handling and edge case tests."""

from unittest.mock import patch
from tests.api.conftest import basic_headers, ultra_headers, ATM_BS_CALL


class TestErrorHandling:

    def test_missing_sigma_422(self, client):
        r = client.post("/price", json={"model": "bs", "S": 100, "K": 100,
                                        "T": 1.0, "r": 0.05},
                        headers=basic_headers())
        assert r.status_code == 422

    def test_wrong_type_422(self, client):
        r = client.post("/price", json={**ATM_BS_CALL, "S": "bad"},
                        headers=basic_headers())
        assert r.status_code == 422

    def test_negative_spot_422(self, client):
        r = client.post("/price", json={**ATM_BS_CALL, "S": -10.0},
                        headers=basic_headers())
        assert r.status_code == 422

    def test_unknown_endpoint_blocked(self, client):
        """Unknown paths are blocked by tier middleware (403) or app (404)."""
        r = client.post("/nonexistent", json={}, headers=basic_headers())
        assert r.status_code in (403, 404, 405)

    def test_get_on_post_405(self, client):
        r = client.get("/price", headers=basic_headers())
        assert r.status_code == 405

    def test_empty_body_422(self, client):
        r = client.post("/price", json={}, headers=basic_headers())
        assert r.status_code == 422

    def test_500_returns_json(self, client):
        with patch("engine.dispatcher.price",
                   side_effect=RuntimeError("simulated")):
            r = client.post("/price", json=ATM_BS_CALL,
                            headers=basic_headers())
        assert r.status_code == 500
        assert "error" in r.json() or "detail" in r.json()
        assert "<html>" not in r.text.lower()

    def test_scenario_multiple_shocks(self, client):
        body = {"S": 100, "K": 100, "T": 1.0, "r": 0.05, "sigma": 0.20,
                "q": 0.0, "option_type": "call", "model": "bs",
                "shocks": [{"dS_pct": 0.05, "label": "up5"},
                           {"dS_pct": -0.05, "label": "dn5"},
                           {"dsigma": 0.05, "label": "vol_up"}]}
        r = client.post("/scenario", json=body, headers=ultra_headers())
        assert r.status_code == 200
        assert len(r.json()["results"]) == 3
        labels = [res["label"] for res in r.json()["results"]]
        assert "up5" in labels and "dn5" in labels

    def test_global_exception_handler(self, client):
        # Verify the global handler converts unexpected errors to JSON (not HTML).
        with patch("engine.dispatcher.price",
                   side_effect=RuntimeError("pricing failure")):
            r = client.post("/price", json=ATM_BS_CALL,
                            headers=basic_headers())
        assert r.status_code >= 400
        assert "<html>" not in r.text.lower()

    def test_greeks_internal_error_500(self, client):
        with patch("engine.dispatcher.greeks",
                   side_effect=RuntimeError("boom")):
            r = client.post("/greeks", json=ATM_BS_CALL,
                            headers=basic_headers())
        assert r.status_code == 500

    def test_iv_internal_error_500(self, client):
        with patch("engine.dispatcher.implied_vol",
                   side_effect=RuntimeError("boom")):
            r = client.post("/iv", json={
                "model": "bs", "S": 100, "K": 100, "T": 1.0, "r": 0.05,
                "q": 0.0, "market_price": 10.0, "option_type": "call"},
                headers=basic_headers())
        assert r.status_code == 500
