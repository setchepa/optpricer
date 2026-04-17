"""Tests for analytics endpoints."""

from tests.api.conftest import pro_headers, ultra_headers, basic_headers
from engine.models.black_scholes import bs_price


def _quotes(strikes, T, sigma_fn):
    return [{"K": K, "T": T,
             "market_price": bs_price(100, K, T, 0.05, sigma_fn(K),
                                      option_type="call" if K >= 100 else "put"),
             "option_type": "call" if K >= 100 else "put", "weight": 1.0}
            for K in strikes]


class TestSurface:

    def test_pro_tier(self, client):
        body = {"S": 100, "r": 0.05, "q": 0.0, "model": "svi",
                "quotes": _quotes([85, 90, 95, 100, 105, 110, 115], 1.0,
                                  lambda K: max(0.10, 0.25 - 0.001 * (K - 100)))}
        r = client.post("/surface", json=body, headers=pro_headers())
        assert r.status_code == 200
        assert len(r.json()["slices"]) == 1

    def test_surface_open_all_tiers(self, client):
        # Traction phase: all tiers open
        body = {"S": 100, "r": 0.05, "q": 0.0,
                "quotes": _quotes([95, 100, 105], 1.0, lambda K: 0.20)}
        r = client.post("/surface", json=body, headers=basic_headers())
        assert r.status_code == 200

    def test_low_T_warning(self, client):
        q = _quotes([95, 98, 100, 102, 105], 0.02, lambda K: 0.20)
        q += _quotes([85, 90, 95, 100, 105, 110, 115], 1.0, lambda K: 0.20)
        body = {"S": 100, "r": 0.05, "q": 0.0, "model": "svi", "quotes": q}
        r = client.post("/surface", json=body, headers=pro_headers())
        assert r.status_code == 200
        near = [s for s in r.json()["slices"] if s["T"] < 0.05]
        assert all(s["svi_skipped_reason"] is not None for s in near)


class TestStrategy:

    def test_straddle(self, client):
        body = {"S": 100, "r": 0.05, "q": 0.0, "model": "bs",
                "legs": [
                    {"K": 100, "T": 1.0, "option_type": "call",
                     "position": 1, "sigma": 0.20},
                    {"K": 100, "T": 1.0, "option_type": "put",
                     "position": 1, "sigma": 0.20}]}
        r = client.post("/strategy", json=body, headers=pro_headers())
        assert r.status_code == 200
        assert len(r.json()["breakevens"]) == 2

    def test_long_call_unbounded(self, client):
        body = {"S": 100, "r": 0.05, "q": 0.0, "model": "bs",
                "legs": [{"K": 100, "T": 1.0, "option_type": "call",
                          "position": 1, "sigma": 0.20}]}
        r = client.post("/strategy", json=body, headers=pro_headers())
        assert r.json()["max_profit"] is None
        assert r.json()["max_profit_bounded"] is False

    def test_strategy_open_all_tiers(self, client):
        # Traction phase: all tiers open
        body = {"S": 100, "r": 0.05, "q": 0.0, "model": "bs",
                "legs": [{"K": 100, "T": 1.0, "option_type": "call",
                          "position": 1, "sigma": 0.20}]}
        r = client.post("/strategy", json=body, headers=basic_headers())
        assert r.status_code == 200


class TestScenario:

    def test_ultra_only(self, client):
        body = {"S": 100, "K": 100, "T": 1.0, "r": 0.05, "sigma": 0.20,
                "q": 0.0, "option_type": "call", "model": "bs",
                "shocks": [{"dS_pct": 0.10, "label": "up10"}]}
        r = client.post("/scenario", json=body, headers=ultra_headers())
        assert r.status_code == 200
        assert r.json()["results"][0]["pnl"] > 0

    def test_scenario_open_all_tiers(self, client):
        # Traction phase: all tiers open
        body = {"S": 100, "K": 100, "T": 1.0, "r": 0.05, "sigma": 0.20,
                "q": 0.0, "option_type": "call", "model": "bs",
                "shocks": [{"dS_pct": 0.10}]}
        r = client.post("/scenario", json=body, headers=pro_headers())
        assert r.status_code == 200

    def test_attribution(self, client):
        body = {"S": 100, "K": 100, "T": 1.0, "r": 0.05, "sigma": 0.20,
                "q": 0.0, "option_type": "call", "model": "bs",
                "shocks": [{"dS_pct": 0.05, "label": "up5"}]}
        r = client.post("/scenario", json=body, headers=ultra_headers())
        attr = r.json()["results"][0]["pnl_attribution"]
        assert "delta_pnl" in attr
        assert "vanna_pnl" in attr
        assert "converges" in attr


class TestAnalyticsEdgeCases:

    def test_surface_exception_500(self, client):
        """L40-41: build_surface raises → 500 JSON."""
        from unittest.mock import patch
        quotes = [{"K": 100, "T": 1.0, "market_price": 10.0,
                   "option_type": "call", "weight": 1.0}] * 3
        with patch("engine.analytics.surface.build_surface",
                   side_effect=RuntimeError("boom")):
            r = client.post("/surface", json={"S": 100, "r": 0.05, "q": 0.0,
                                              "quotes": quotes},
                            headers=pro_headers())
        assert r.status_code == 500
        assert "<html>" not in r.text.lower()

    def test_strategy_exception_500(self, client):
        """L57-58: strategy_pnl raises → 500 JSON."""
        from unittest.mock import patch
        body = {"S": 100, "r": 0.05, "q": 0.0, "model": "bs",
                "legs": [{"K": 100, "T": 1.0, "option_type": "call",
                          "position": 1, "sigma": 0.20}]}
        with patch("engine.analytics.strategy.strategy_pnl",
                   side_effect=RuntimeError("boom")):
            r = client.post("/strategy", json=body, headers=pro_headers())
        assert r.status_code == 500

    def test_scenario_exception_500(self, client):
        """L78-79: run_scenario raises → 500 JSON."""
        from unittest.mock import patch
        body = {"S": 100, "K": 100, "T": 1.0, "r": 0.05, "sigma": 0.20,
                "q": 0.0, "option_type": "call", "model": "bs",
                "shocks": [{"dS_pct": 0.05}]}
        with patch("engine.analytics.scenario.run_scenario",
                   side_effect=RuntimeError("boom")):
            r = client.post("/scenario", json=body, headers=ultra_headers())
        assert r.status_code == 500

    def test_surface_open_free(self, client):
        """Traction phase: free tier can access /surface."""
        from tests.api.conftest import free_headers
        quotes = [{"K": 100, "T": 1.0, "market_price": 10.0,
                   "option_type": "call", "weight": 1.0}] * 3
        r = client.post("/surface", json={"S": 100, "r": 0.05, "q": 0.0,
                                          "quotes": quotes},
                        headers=free_headers())
        assert r.status_code == 200

    def test_strategy_open_free(self, client):
        """Traction phase: free tier can access /strategy."""
        from tests.api.conftest import free_headers
        body = {"S": 100, "r": 0.05, "q": 0.0, "model": "bs",
                "legs": [{"K": 100, "T": 1.0, "option_type": "call",
                          "position": 1, "sigma": 0.20}]}
        r = client.post("/strategy", json=body, headers=free_headers())
        assert r.status_code == 200

    def test_scenario_open_free(self, client):
        """Traction phase: free tier can access /scenario."""
        from tests.api.conftest import free_headers
        body = {"S": 100, "K": 100, "T": 1.0, "r": 0.05, "sigma": 0.20,
                "q": 0.0, "option_type": "call", "model": "bs",
                "shocks": [{"dS_pct": 0.05}]}
        r = client.post("/scenario", json=body, headers=free_headers())
        assert r.status_code == 200

    def test_numpy_int_in_scenario_response(self, client):
        """L20: _convert_numpy handles numpy.integer."""
        body = {"S": 100, "K": 100, "T": 1.0, "r": 0.05, "sigma": 0.20,
                "q": 0.0, "option_type": "call", "model": "bs",
                "shocks": [{"dS_pct": 0.05, "label": "up5"}]}
        r = client.post("/scenario", json=body, headers=ultra_headers())
        assert r.status_code == 200

    def test_strategy_with_spot_range(self, client):
        body = {"S": 100, "r": 0.05, "q": 0.0, "model": "bs",
                "legs": [{"K": 100, "T": 1.0, "option_type": "call",
                          "position": 1, "sigma": 0.20}],
                "spot_range": [80.0, 120.0, 41]}
        r = client.post("/strategy", json=body, headers=pro_headers())
        assert r.status_code == 200
        assert len(r.json()["pnl_grid"]) == 41
