"""Tests for volatility surface analytics."""

import math
import pytest
import numpy as np

from engine.models.black_scholes import bs_price
from engine.analytics.surface import (
    OptionQuote, extract_iv_surface, fit_svi_slice,
    svi_vol, build_surface, interpolate_vol,
)


def make_synthetic_chain(S, r, q, T_list, K_list, sigma_func):
    """Build synthetic option chain from known BS prices."""
    quotes = []
    for T in T_list:
        for K in K_list:
            sigma = sigma_func(K, T)
            ot = "call" if K > S else "put"
            price = bs_price(S=S, K=K, T=T, r=r, sigma=sigma,
                             q=q, option_type=ot)
            quotes.append(OptionQuote(K=K, T=T, market_price=price,
                                     option_type=ot))
    return quotes


FLAT_SIGMA = 0.20


class TestIVExtraction:

    def test_flat_surface(self):
        quotes = make_synthetic_chain(
            S=100, r=0.05, q=0.0,
            T_list=[0.25, 0.5, 1.0, 2.0],
            K_list=[80, 90, 95, 100, 105, 110, 120],
            sigma_func=lambda K, T: FLAT_SIGMA,
        )
        extracted, failures = extract_iv_surface(
            quotes=quotes, S=100, r=0.05, q=0.0, model="bs")
        assert len(failures) == 0, f"Failures: {failures}"
        for e in extracted:
            assert abs(e["iv"] - FLAT_SIGMA) < 1e-4, \
                f"K={e['K']},T={e['T']}: IV={e['iv']:.5f}"


class TestSVIFit:

    def test_flat_surface(self):
        F = 100 * np.exp(0.05 * 1.0)
        strikes = [80, 90, 95, 100, 105, 110, 120]
        ivs = [FLAT_SIGMA] * len(strikes)
        result = fit_svi_slice(strikes=strikes, ivs=ivs, F=F, T=1.0)
        assert result["converged"]
        assert result["fit_error"] < 0.001

    def test_skew_surface(self):
        F = 100 * np.exp(0.05 * 1.0)
        strikes = [80, 85, 90, 95, 100, 105, 110, 115, 120]
        ivs = [0.28, 0.26, 0.24, 0.22, 0.20, 0.19, 0.18, 0.175, 0.17]
        result = fit_svi_slice(strikes=strikes, ivs=ivs, F=F, T=1.0)
        assert result["converged"]
        assert result["fit_error"] < 0.005

    def test_too_few_points(self):
        result = fit_svi_slice(strikes=[100, 105], ivs=[0.20, 0.19],
                               F=100, T=1.0)
        assert not result["converged"]
        assert result["params"] is None

    def test_svi_vol_evaluation(self):
        F = 100 * np.exp(0.05)
        strikes = [80, 90, 95, 100, 105, 110, 120]
        ivs = [FLAT_SIGMA] * len(strikes)
        result = fit_svi_slice(strikes, ivs, F, 1.0)
        if result["converged"]:
            k = np.log(100 / F)
            iv = svi_vol(k, result["params"], result["T"])
            assert abs(iv - FLAT_SIGMA) < 0.005


class TestBuildSurface:

    def test_term_structure_non_decreasing(self):
        quotes = make_synthetic_chain(
            S=100, r=0.05, q=0.0,
            T_list=[0.25, 0.5, 1.0, 2.0],
            K_list=[90, 95, 100, 105, 110],
            sigma_func=lambda K, T: 0.20 + 0.01 * T,
        )
        surface = build_surface(quotes=quotes, S=100, r=0.05, q=0.0)
        ts = surface.term_structure
        for i in range(len(ts) - 1):
            assert ts[i + 1]["total_variance"] >= ts[i]["total_variance"] - 1e-6
        assert surface.calendar_arb is True

    def test_calendar_arb_detected(self):
        quotes = make_synthetic_chain(
            S=100, r=0.05, q=0.0,
            T_list=[0.25, 0.5, 1.0],
            K_list=[95, 100, 105],
            # Total variance must decrease: need sigma^2*T to decrease
            # sigma=0.50 at T=0.25: tv=0.0625, sigma=0.20 at T=1.0: tv=0.04
            sigma_func=lambda K, T: 0.50 - 0.30 * T,
        )
        surface = build_surface(quotes=quotes, S=100, r=0.05, q=0.0)
        assert surface.calendar_arb is False

    def test_skew_sign_equity(self):
        quotes = make_synthetic_chain(
            S=100, r=0.05, q=0.0,
            T_list=[1.0],
            K_list=[80, 85, 90, 95, 100, 105, 110, 115, 120],
            sigma_func=lambda K, T: max(0.05, 0.25 - 0.001 * (K - 100)),
        )
        surface = build_surface(quotes=quotes, S=100, r=0.05, q=0.0)
        assert len(surface.slices) == 1
        assert surface.slices[0].skew < 0

    def test_insufficient_quotes_fallback(self):
        quotes = [
            OptionQuote(K=95, T=1.0, market_price=bs_price(100, 95, 1.0, 0.05, 0.20, option_type="put"), option_type="put"),
            OptionQuote(K=100, T=1.0, market_price=bs_price(100, 100, 1.0, 0.05, 0.20), option_type="call"),
            OptionQuote(K=105, T=1.0, market_price=bs_price(100, 105, 1.0, 0.05, 0.20), option_type="call"),
        ]
        surface = build_surface(quotes=quotes, S=100, r=0.05, q=0.0, model="svi")
        assert len(surface.slices) == 1
        assert surface.slices[0].svi_params is None

    def test_empty_quotes(self):
        surface = build_surface(quotes=[], S=100, r=0.05, q=0.0)
        assert surface.slices == []
        assert surface.term_structure == []

    def test_all_outputs_finite(self):
        quotes = make_synthetic_chain(
            S=100, r=0.05, q=0.0,
            T_list=[0.5, 1.0],
            K_list=[90, 95, 100, 105, 110],
            sigma_func=lambda K, T: FLAT_SIGMA,
        )
        surface = build_surface(quotes=quotes, S=100, r=0.05, q=0.0)
        for sl in surface.slices:
            assert math.isfinite(sl.atm_iv)
            assert math.isfinite(sl.skew)
            assert math.isfinite(sl.fit_error)
            for iv in sl.ivs:
                assert math.isfinite(iv)

    def test_raw_model(self):
        quotes = make_synthetic_chain(
            S=100, r=0.05, q=0.0,
            T_list=[1.0],
            K_list=[90, 95, 100, 105, 110],
            sigma_func=lambda K, T: FLAT_SIGMA,
        )
        surface = build_surface(quotes=quotes, S=100, r=0.05, q=0.0, model="raw")
        assert surface.slices[0].svi_params is None


class TestInterpolation:

    def test_at_input_point(self):
        quotes = make_synthetic_chain(
            S=100, r=0.05, q=0.0,
            T_list=[0.5, 1.0, 2.0],
            K_list=[90, 95, 100, 105, 110],
            sigma_func=lambda K, T: 0.20,
        )
        surface = build_surface(quotes=quotes, S=100, r=0.05, q=0.0)
        iv = interpolate_vol(surface, K=100, T=1.0)
        assert iv is not None
        assert abs(iv - 0.20) < 0.01

    def test_extrapolation_short_T(self):
        quotes = make_synthetic_chain(
            S=100, r=0.05, q=0.0,
            T_list=[0.5, 1.0],
            K_list=[90, 100, 110],
            sigma_func=lambda K, T: 0.20,
        )
        surface = build_surface(quotes=quotes, S=100, r=0.05, q=0.0)
        iv = interpolate_vol(surface, K=100, T=0.1)
        assert iv is not None

    def test_single_slice_returns_none(self):
        quotes = make_synthetic_chain(
            S=100, r=0.05, q=0.0,
            T_list=[1.0],
            K_list=[90, 100, 110],
            sigma_func=lambda K, T: 0.20,
        )
        surface = build_surface(quotes=quotes, S=100, r=0.05, q=0.0)
        assert interpolate_vol(surface, K=100, T=1.0) is None

    def test_extrapolation_beyond_last(self):
        quotes = make_synthetic_chain(
            S=100, r=0.05, q=0.0, T_list=[0.5, 1.0],
            K_list=[90, 100, 110], sigma_func=lambda K, T: 0.20)
        surface = build_surface(quotes=quotes, S=100, r=0.05, q=0.0)
        iv = interpolate_vol(surface, K=100, T=3.0)
        assert iv is not None and math.isfinite(iv)

    def test_empty_surface_returns_none(self):
        surface = build_surface(quotes=[], S=100, r=0.05, q=0.0)
        assert interpolate_vol(surface, K=100, T=1.0) is None

    def test_interpolate_uses_svi(self):
        """Uses svi_vol branch when svi_params fitted."""
        quotes = make_synthetic_chain(
            S=100, r=0.05, q=0.0, T_list=[0.5, 1.0],
            K_list=[80, 85, 90, 95, 100, 105, 110, 115, 120],
            sigma_func=lambda K, T: 0.20)
        surface = build_surface(quotes=quotes, S=100, r=0.05, q=0.0, model="svi")
        fitted = [sl for sl in surface.slices if sl.svi_params is not None]
        assert len(fitted) > 0
        iv = interpolate_vol(surface, K=100, T=0.75)
        assert iv is not None and math.isfinite(iv)

    def test_single_point_slice_interpolation(self):
        """Slice with 1 point: returns that single IV."""
        from engine.analytics.surface import OptionQuote
        quotes = [
            OptionQuote(K=100, T=0.5, market_price=bs_price(100, 100, 0.5, 0.05, 0.20), option_type="call"),
            OptionQuote(K=100, T=1.0, market_price=bs_price(100, 100, 1.0, 0.05, 0.20), option_type="call"),
        ]
        surface = build_surface(quotes=quotes, S=100, r=0.05, q=0.0)
        iv = interpolate_vol(surface, K=90, T=0.75)
        assert iv is not None


class TestSVIButterflyArbitrage:

    def test_flat_no_arb(self):
        from engine.analytics.surface import fit_svi_slice, check_svi_butterfly_arbitrage
        F = 100 * np.exp(0.05)
        strikes = [80, 90, 95, 100, 105, 110, 120]
        result = fit_svi_slice(strikes, [0.20] * 7, F, 1.0)
        if result["converged"]:
            check = check_svi_butterfly_arbitrage(result["params"], 1.0)
            assert check["butterfly_free"]

    def test_build_surface_reports_butterfly(self):
        from engine.analytics.surface import OptionQuote
        quotes = [
            OptionQuote(K=K, T=1.0,
                        market_price=bs_price(100, K, 1.0, 0.05, max(0.05, 0.25 - 0.001 * (K - 100))),
                        option_type="call" if K >= 100 else "put")
            for K in [85, 90, 95, 100, 105, 110, 115]
        ]
        surface = build_surface(quotes=quotes, S=100, r=0.05, q=0.0)
        assert hasattr(surface.slices[0], "butterfly_arb")
        assert hasattr(surface, "any_butterfly_arb")

    def test_known_extreme_params(self):
        from engine.analytics.surface import check_svi_butterfly_arbitrage
        bad = {"a": 0.01, "b": 1.5, "rho": -0.9, "m": 0.0, "sigma": 0.01}
        check = check_svi_butterfly_arbitrage(bad, 1.0)
        assert isinstance(check["butterfly_free"], bool)
        assert isinstance(check["min_density"], float)


class TestSurfaceCoverage:
    """Cover remaining uncovered lines."""

    def test_extract_iv_with_crr(self):
        """Lines 74-77: failure path in extract_iv; line via CRR model."""
        from engine.analytics.surface import extract_iv_surface, OptionQuote
        quotes = [
            OptionQuote(K=100, T=1.0, market_price=bs_price(100, 100, 1.0, 0.05, 0.20),
                        option_type="call"),
        ]
        extracted, _ = extract_iv_surface(quotes, S=100, r=0.05, q=0.02, model="crr")
        assert len(extracted) > 0

    def test_extract_iv_failures(self):
        """Lines 74-77: contracts that fail IV extraction."""
        from engine.analytics.surface import extract_iv_surface, OptionQuote
        quotes = [
            OptionQuote(K=100, T=1.0, market_price=-1.0, option_type="call"),
        ]
        extracted, failures = extract_iv_surface(quotes, S=100, r=0.05)
        assert len(failures) > 0
        assert len(extracted) == 0

    def test_extract_iv_outlier_filter(self):
        """Lines 84-88: IV outlier and extreme moneyness filters."""
        from engine.analytics.surface import extract_iv_surface, OptionQuote
        # Very deep OTM: moneyness > 2.0 → filtered
        quotes = [
            OptionQuote(K=250, T=1.0, market_price=0.001, option_type="call"),
        ]
        extracted, failures = extract_iv_surface(quotes, S=100, r=0.05)
        # Should be filtered or fail
        assert len(extracted) == 0

    def test_svi_fit_exception(self):
        """Lines 159-160: scipy.optimize.minimize raises."""
        from unittest.mock import patch
        from engine.analytics.surface import fit_svi_slice
        F = 100 * np.exp(0.05)
        with patch("engine.analytics.surface.minimize",
                   side_effect=RuntimeError("fail")):
            result = fit_svi_slice([85, 90, 95, 100, 105, 110, 115],
                                  [0.25] * 7, F, 1.0)
        assert not result["converged"]

    def test_iv_out_of_range_filter(self):
        """Lines 87-89: IV out of [0.001, 5.0] range."""
        from unittest.mock import patch
        from engine.analytics.surface import extract_iv_surface, OptionQuote

        quotes = [OptionQuote(K=100, T=1.0, market_price=5.0, option_type="call")]

        # Mock solve_iv to return converged with extreme IV
        fake_result = {"converged": True, "iv": 0.0001, "error": None}
        with patch("engine.analytics.surface.solve_iv", return_value=fake_result):
            extracted, failures = extract_iv_surface(quotes, S=100, r=0.05)

        assert len(failures) == 1
        assert "out of range" in failures[0]

    def test_build_surface_svi_not_converged(self):
        """Line 249: SVI fit does not converge → svi_params=None."""
        from unittest.mock import patch
        from engine.analytics.surface import OptionQuote
        quotes = make_synthetic_chain(
            S=100, r=0.05, q=0.0, T_list=[1.0],
            K_list=[85, 90, 95, 100, 105, 110, 115],
            sigma_func=lambda K, T: 0.20)
        with patch("engine.analytics.surface.fit_svi_slice",
                   return_value={"converged": False, "params": None,
                                 "fit_error": None, "n_points": 7, "T": 1.0}):
            surface = build_surface(quotes=quotes, S=100, r=0.05, q=0.0, model="svi")
        assert surface.slices[0].svi_params is None


class TestSVIMinimumT:

    def test_near_expiry_falls_back_to_raw(self):
        from engine.analytics.surface import SVI_MIN_T
        T_near = SVI_MIN_T * 0.5
        quotes = make_synthetic_chain(
            S=100, r=0.05, q=0.0, T_list=[T_near],
            K_list=[95, 98, 100, 102, 105, 108, 110],
            sigma_func=lambda K, T: 0.20)
        surface = build_surface(quotes=quotes, S=100, r=0.05, q=0.0, model="svi")
        sl = surface.slices[0]
        assert sl.svi_params is None
        assert sl.svi_skipped_reason is not None
        assert len(surface.low_T_warnings) > 0

    def test_above_threshold_fits_svi(self):
        from engine.analytics.surface import SVI_MIN_T
        T_ok = SVI_MIN_T * 2
        quotes = make_synthetic_chain(
            S=100, r=0.05, q=0.0, T_list=[T_ok],
            K_list=[85, 90, 95, 100, 105, 110, 115],
            sigma_func=lambda K, T: 0.20)
        surface = build_surface(quotes=quotes, S=100, r=0.05, q=0.0, model="svi")
        sl = surface.slices[0]
        if sl.svi_params is not None:
            assert sl.svi_skipped_reason is None

    def test_raw_fit_error_empty(self):
        from engine.analytics.surface import _raw_fit_error
        assert _raw_fit_error([]) == 0.0

    def test_svi_rmse_not_affected_by_near_term(self):
        """Adding near-term slice must not change RMSE of longer slices."""
        from engine.analytics.surface import SVI_MIN_T
        base = make_synthetic_chain(
            S=100, r=0.05, q=0.0, T_list=[0.25, 0.5, 1.0, 2.0],
            K_list=[80, 85, 90, 95, 100, 105, 110, 115, 120],
            sigma_func=lambda K, T: max(0.05, 0.25 - 0.001 * (K - 100) + 0.01 * T))
        s1 = build_surface(base, S=100, r=0.05, q=0.0, model="svi")

        from engine.analytics.surface import OptionQuote
        near = [OptionQuote(K=K, T=SVI_MIN_T * 0.3,
                            market_price=bs_price(100, K, SVI_MIN_T * 0.3, 0.05, 0.20,
                                                  option_type="call" if K >= 100 else "put"),
                            option_type="call" if K >= 100 else "put")
                for K in [95, 100, 105]]
        s2 = build_surface(base + near, S=100, r=0.05, q=0.0, model="svi")

        rmse1 = {sl.T: sl.fit_error for sl in s1.slices if sl.T >= SVI_MIN_T}
        rmse2 = {sl.T: sl.fit_error for sl in s2.slices if sl.T >= SVI_MIN_T}
        for T_val, rmse in rmse1.items():
            match = [v for k, v in rmse2.items() if abs(k - T_val) < 1e-6]
            assert match and abs(match[0] - rmse) < 1e-8, \
                f"T={T_val} RMSE changed when near-term slice added"


class TestSVIInitialGuess:

    def test_short_dated_converges(self):
        """T=0.104yr: old b_0=0.1 caused 20% RMSE. Fixed should be < 2%."""
        from engine.analytics.surface import fit_svi_slice
        T = 0.104
        F = 100 * np.exp(0.05 * T)
        strikes = [85, 90, 92, 94, 96, 98, 100, 102, 104, 106, 108, 110, 115]
        ivs = [0.35, 0.31, 0.29, 0.27, 0.26, 0.24, 0.22,
               0.21, 0.20, 0.19, 0.185, 0.18, 0.17]
        result = fit_svi_slice(strikes, ivs, F, T)
        assert result["converged"]
        assert result["fit_error"] < 0.02, \
            f"T=0.104 RMSE = {result['fit_error']*100:.2f}%"

    def test_long_dated_unaffected(self):
        """T=2.0yr: scaling must not worsen long-dated fits."""
        from engine.analytics.surface import fit_svi_slice
        T = 2.0
        F = 100 * np.exp(0.05 * T)
        strikes = [70, 80, 90, 95, 100, 105, 110, 120, 130]
        ivs = [0.35, 0.30, 0.26, 0.24, 0.22, 0.21, 0.20, 0.19, 0.18]
        result = fit_svi_slice(strikes, ivs, F, T)
        assert result["converged"]
        assert result["fit_error"] < 0.005

    @pytest.mark.parametrize("T", [0.05, 0.1, 0.25, 0.5, 1.0, 2.0])
    def test_converges_across_term_structure(self, T):
        from engine.analytics.surface import fit_svi_slice
        F = 100 * np.exp(0.05 * T)
        strikes = [80, 85, 90, 95, 100, 105, 110, 115, 120]
        # Moderate skew that's realistic across all T
        ivs = [max(0.10, 0.25 + 0.001 * (100 - K)) for K in strikes]
        result = fit_svi_slice(strikes, ivs, F, T)
        assert result["converged"], f"T={T}: did not converge"
        assert result["fit_error"] < 0.02, \
            f"T={T}: RMSE={result['fit_error']*100:.3f}%"
