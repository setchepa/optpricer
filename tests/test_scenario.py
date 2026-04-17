"""Tests for scenario shock engine."""

import math
import pytest

from engine.models.black_scholes import bs_greeks
from engine.analytics.scenario import (
    Shock, run_scenario, run_scenario_batch,
    apply_shock, standard_risk_report, STANDARD_SHOCKS,
)

BASE = {"S": 100, "K": 100, "T": 1.0, "r": 0.05, "sigma": 0.20,
        "q": 0.0, "option_type": "call", "model": "bs"}


class TestScenario:

    def test_no_shock_returns_base(self):
        results = run_scenario(**BASE, shocks=[Shock(label="zero")])
        assert len(results) == 1
        assert abs(results[0].pnl) < 1e-8

    def test_spot_up_increases_call(self):
        results = run_scenario(**BASE,
                               shocks=[Shock(dS_pct=+0.10, label="up10")])
        assert results[0].pnl > 0

    def test_spot_down_increases_put(self):
        params = {**BASE, "option_type": "put"}
        results = run_scenario(**params,
                               shocks=[Shock(dS_pct=-0.10, label="dn10")])
        assert results[0].pnl > 0

    def test_vol_up_increases_both(self):
        for opt in ["call", "put"]:
            params = {**BASE, "option_type": opt}
            results = run_scenario(**params,
                                   shocks=[Shock(dsigma=+0.05, label="v5")])
            assert results[0].pnl > 0

    def test_time_decay_reduces_price(self):
        for opt in ["call", "put"]:
            params = {**BASE, "option_type": opt}
            results = run_scenario(**params,
                                   shocks=[Shock(dT=-5 / 252, label="1wk")])
            assert results[0].pnl < 0

    def test_crisis_scenario(self):
        crisis = STANDARD_SHOCKS["crisis"]
        call_r = run_scenario(**BASE, shocks=[crisis])
        put_r = run_scenario(**{**BASE, "option_type": "put"}, shocks=[crisis])
        assert call_r[0].pnl < 0
        assert put_r[0].pnl > 0

    def test_multiple_shocks(self):
        shocks = [
            Shock(dS_pct=+0.05, label="up5"),
            Shock(dS_pct=-0.05, label="dn5"),
            Shock(dsigma=+0.05, label="vol5"),
        ]
        results = run_scenario(**BASE, shocks=shocks)
        assert len(results) == 3
        assert results[0].label == "up5"
        assert results[1].label == "dn5"
        assert results[2].label == "vol5"

    def test_pnl_consistent_with_delta(self):
        dS = 1.0
        results = run_scenario(**BASE, shocks=[Shock(dS=dS, label="dS1")])
        g = bs_greeks(S=100, K=100, T=1.0, r=0.05, sigma=0.20)
        delta_approx = g["delta"] * dS
        assert abs(results[0].pnl - delta_approx) < 0.05

    def test_spot_clamp_at_zero(self):
        S_new, _, _, _ = apply_shock(S=5, sigma=0.20, T=1.0, r=0.05,
                                     shock=Shock(dS_pct=-1.0))
        assert S_new >= 0.01

    def test_vol_clamp(self):
        _, sig_new, _, _ = apply_shock(S=100, sigma=0.10, T=1.0, r=0.05,
                                       shock=Shock(dsigma=-0.20))
        assert sig_new >= 0.001

    def test_time_clamp(self):
        _, _, T_new, _ = apply_shock(S=100, sigma=0.20, T=0.01, r=0.05,
                                     shock=Shock(dT=-1.0))
        assert T_new >= 0.0

    def test_absolute_vs_pct_priority(self):
        # Absolute takes precedence
        S_new, _, _, _ = apply_shock(S=100, sigma=0.20, T=1.0, r=0.05,
                                     shock=Shock(dS=10, dS_pct=0.50))
        assert abs(S_new - 110) < 0.01  # dS=10 used, not dS_pct=50%

    def test_none_shocks_returns_base(self):
        results = run_scenario(**BASE, shocks=None)
        assert len(results) == 1
        assert abs(results[0].pnl) < 1e-8


class TestStandardRiskReport:

    def test_structure(self):
        report = standard_risk_report(**{k: v for k, v in BASE.items()})
        for key in ["base_price", "base_greeks", "scenarios",
                    "worst_case", "best_case", "pnl_range"]:
            assert key in report
        assert len(report["scenarios"]) == len(STANDARD_SHOCKS)

    def test_all_standard_shocks_run(self):
        report = standard_risk_report(**{k: v for k, v in BASE.items()})
        labels = [s["label"] for s in report["scenarios"]]
        for shock in STANDARD_SHOCKS.values():
            assert shock.label in labels

    def test_subset_shocks(self):
        report = standard_risk_report(
            **{k: v for k, v in BASE.items()},
            shock_names=["spot_up_10", "vol_up_5"])
        assert len(report["scenarios"]) == 2

    def test_worst_best_case(self):
        report = standard_risk_report(**{k: v for k, v in BASE.items()})
        assert report["worst_case"]["pnl"] <= report["best_case"]["pnl"]


class TestBatch:

    def test_order_preserved(self):
        contracts = [
            {**BASE, "K": 95},
            {**BASE, "K": 100},
            {**BASE, "K": 105},
        ]
        shocks = [Shock(dS_pct=+0.05)]
        results = run_scenario_batch(contracts, shocks)
        assert len(results) == 3
        assert results[0]["contract_params"]["K"] == 95
        assert results[2]["contract_params"]["K"] == 105

    def test_all_outputs_finite(self):
        results = run_scenario(
            **BASE,
            shocks=[Shock(dS_pct=0.10), Shock(dsigma=0.05)])
        for r in results:
            assert math.isfinite(r.pnl)
            assert math.isfinite(r.price_shocked)
            assert math.isfinite(r.delta_shocked)


class TestScenarioCoverage:

    def test_crr_model_routing(self):
        """Lines 103, 112: CRR routing in _price_model/_greeks_model."""
        results = run_scenario(S=100, K=100, T=1.0, r=0.05, sigma=0.20,
                               option_type="put", model="crr",
                               shocks=[Shock(dS_pct=0.05, label="up5")])
        assert len(results) == 1
        assert results[0].pnl != 0

    def test_empty_shocks_returns_base(self):
        results = run_scenario(**BASE, shocks=[])
        assert len(results) == 1
        assert abs(results[0].pnl) < 1e-8

    def test_dsigma_pct(self):
        _, sig_new, _, _ = apply_shock(S=100, sigma=0.20, T=1.0, r=0.05,
                                       shock=Shock(dsigma_pct=0.25))
        assert abs(sig_new - 0.25) < 1e-8


class TestPnLAttribution:

    def test_components_sum_to_pnl(self):
        """Mathematical identity: components + residual == actual P&L."""
        shocks = [
            Shock(dS_pct=+0.01, label="small_up"),
            Shock(dS_pct=-0.20, dsigma=+0.15, label="crisis"),
            Shock(dS_pct=+0.30, dsigma=-0.10, label="rally"),
            Shock(dT=-0.25, label="3mo_decay"),
        ]
        results = run_scenario(S=100, K=100, T=1.0, r=0.05,
                               sigma=0.20, option_type="call",
                               model="bs", shocks=shocks)
        for r in results:
            attr = r.pnl_attribution
            total = (attr["delta_pnl"] + attr["gamma_pnl"] +
                     attr["vega_pnl"] + attr["theta_pnl"] +
                     attr["vanna_pnl"] + attr["volga_pnl"] +
                     attr["residual"])
            assert abs(total - r.pnl) < 1e-4, \
                f"{r.label}: sum={total:.5f}, pnl={r.pnl:.5f}"

    def test_small_shock_high_explained(self):
        """1% shock: delta+gamma+vega explains >99%."""
        results = run_scenario(S=100, K=100, T=1.0, r=0.05, sigma=0.20,
                               option_type="call", model="bs",
                               shocks=[Shock(dS_pct=+0.01)])
        attr = results[0].pnl_attribution
        second = abs(attr["delta_pnl"] + attr["gamma_pnl"] + attr["vega_pnl"])
        if abs(results[0].pnl) > 1e-8:
            assert second / abs(results[0].pnl) > 0.99

    def test_large_shock_residual_grows(self):
        """Residual grows monotonically with shock size."""
        sizes = [0.02, 0.05, 0.10, 0.20]
        residuals = []
        for s in sizes:
            r = run_scenario(S=100, K=100, T=1.0, r=0.05, sigma=0.20,
                             option_type="call", model="bs",
                             shocks=[Shock(dS_pct=-s)])[0]
            residuals.append(abs(r.pnl_attribution["residual"]))
        for i in range(len(residuals) - 1):
            assert residuals[i] <= residuals[i + 1] + 1e-6

    def test_delta_dominates_small_spot_shock(self):
        r = run_scenario(S=100, K=100, T=1.0, r=0.05, sigma=0.20,
                         option_type="call", model="bs",
                         shocks=[Shock(dS=0.5)])[0]
        assert abs(r.pnl_attribution["delta_pnl"]) > abs(r.pnl_attribution["gamma_pnl"])

    def test_attribution_signs_correct(self):
        r1 = run_scenario(S=100, K=100, T=1.0, r=0.05, sigma=0.20,
                          option_type="call", model="bs",
                          shocks=[Shock(dS=+5)])[0]
        assert r1.pnl_attribution["delta_pnl"] > 0
        assert r1.pnl_attribution["gamma_pnl"] > 0

        r2 = run_scenario(S=100, K=100, T=1.0, r=0.05, sigma=0.20,
                          option_type="call", model="bs",
                          shocks=[Shock(dsigma=+0.05)])[0]
        assert r2.pnl_attribution["vega_pnl"] > 0

        r3 = run_scenario(S=100, K=100, T=1.0, r=0.05, sigma=0.20,
                          option_type="call", model="bs",
                          shocks=[Shock(dT=-7 / 365)])[0]
        assert r3.pnl_attribution["theta_pnl"] < 0

    def test_attribution_all_keys_present(self):
        r = run_scenario(S=100, K=100, T=1.0, r=0.05, sigma=0.20,
                         option_type="call", model="bs",
                         shocks=[Shock(dS_pct=+0.05)])[0]
        attr = r.pnl_attribution
        for key in ["delta_pnl", "gamma_pnl", "vega_pnl", "theta_pnl",
                    "vanna_pnl", "volga_pnl", "total_attributed",
                    "residual", "pct_of_pnl", "residual_pct", "converges"]:
            assert key in attr

    def test_vanna_sign_crisis(self):
        r = run_scenario(S=100, K=100, T=1.0, r=0.05, sigma=0.20,
                         option_type="call", model="bs",
                         shocks=[Shock(dS=-20, dsigma=+0.15)])[0]
        assert r.pnl_attribution["vanna_pnl"] > 0

    def test_volga_sign_vol_up(self):
        r = run_scenario(S=100, K=100, T=1.0, r=0.05, sigma=0.20,
                         option_type="call", model="bs",
                         shocks=[Shock(dsigma=+0.05)])[0]
        assert r.pnl_attribution["volga_pnl"] > 0

    def test_converges_flag(self):
        """converges=True for small shocks, False for large."""
        small = run_scenario(S=100, K=100, T=1.0, r=0.05, sigma=0.20,
                             option_type="call", model="bs",
                             shocks=[Shock(dS_pct=+0.01)])[0]
        large = run_scenario(S=100, K=100, T=1.0, r=0.05, sigma=0.20,
                             option_type="call", model="bs",
                             shocks=[Shock(dS_pct=-0.20, dsigma=+0.15)])[0]
        assert small.pnl_attribution["converges"] == True
        assert large.pnl_attribution["converges"] == False

    def test_pct_of_pnl_type(self):
        for shock in [Shock(dS_pct=+0.01), Shock(dS_pct=-0.20)]:
            r = run_scenario(S=100, K=100, T=1.0, r=0.05, sigma=0.20,
                             option_type="call", model="bs",
                             shocks=[shock])[0]
            attr = r.pnl_attribution
            assert isinstance(attr["pct_of_pnl"], float)
            assert isinstance(attr["residual_pct"], float)
            assert abs(attr["pct_of_pnl"]) < 1000
