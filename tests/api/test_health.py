"""Tests for health and info endpoints."""


class TestHealth:

    def test_health(self, client):
        r = client.get("/health")
        assert r.status_code == 200
        assert r.json()["status"] == "ok"
        assert "uptime_seconds" in r.json()

    def test_info(self, client):
        r = client.get("/info")
        assert r.status_code == 200
        d = r.json()
        assert "name" in d
        assert "version" in d
        assert "models" in d
        assert "bs" in d["models"]
        assert "validation" in d
        v = d["validation"]
        assert "iv_convergence" in v
        assert "pcp_compliance" in v
        assert "svi_rmse" in v
