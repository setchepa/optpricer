"""Edge case tests — cases most likely to cause 500 errors in production.

Every test must pass cleanly: no exceptions, no NaN, no inf.
"""

import math
import pytest

from engine.models.black_scholes import bs_price, bs_price_safe, bs_greeks
from engine.models.black76 import b76_price, b76_price_safe, b76_greeks
from engine.models.bachelier import bachelier_price, bachelier_price_safe, bachelier_greeks
from engine.dispatcher import price as dispatch_price
from engine import dispatcher
from engine.iv_solver import solve_iv


class TestShortExpiry:

    def test_one_day_to_expiry(self):
        """T=1/365, ATM. Must return valid price."""
        result = bs_price_safe(100, 100, 1/365, 0.05, 0.30)
        assert math.isfinite(result["price"])
        assert result["price"] >= 0


class TestLongDated:

    def test_ten_year_option(self):
        """T=10.0, ATM. Must return valid price."""
        result = bs_price_safe(100, 100, 10.0, 0.05, 0.30)
        assert math.isfinite(result["price"])
        assert result["price"] > 0


class TestHighVol:

    def test_500_percent_vol(self):
        """sigma=5.0 (500%). Must return valid price."""
        price = bs_price(100, 100, 1.0, 0.05, 5.0)
        assert math.isfinite(price)
        assert price > 0


class TestLowVol:

    def test_point_one_percent_vol(self):
        """sigma=0.001. Price should approximate intrinsic."""
        result = bs_price_safe(100, 100, 1.0, 0.05, 0.001)
        # Very low vol, ATM — price should be small but valid
        assert math.isfinite(result["price"])
        assert result["price"] >= 0


class TestNegativeRate:

    def test_negative_risk_free_rate(self):
        """r=-0.01. BS formula is still valid."""
        result = bs_price_safe(100, 100, 1.0, -0.01, 0.20)
        assert math.isfinite(result["price"])
        assert result["price"] > 0


class TestDeepOTMCall:

    def test_high_strike(self):
        """S=100, K=500. Price should be very small but not NaN."""
        price = bs_price(100, 500, 1.0, 0.05, 0.20)
        assert math.isfinite(price)
        assert price >= 0
        assert price < 1e-6


class TestDeepITMCall:

    def test_low_strike(self):
        """S=100, K=1. Price approx S - K*exp(-r*T), delta approx 1."""
        import numpy as np
        price = bs_price(100, 1, 1.0, 0.05, 0.20)
        expected = 100 - 1 * np.exp(-0.05)
        assert abs(price - expected) < 0.01
        g = bs_greeks(100, 1, 1.0, 0.05, 0.20)
        assert g["delta"] > 0.999


class TestNaNPropagation:

    def test_bs_greeks_no_nan(self):
        g = bs_greeks(100, 100, 1.0, 0.05, 0.20, second_order=True)
        for key, val in g.items():
            if isinstance(val, (int, float)):
                assert math.isfinite(val), f"{key} is not finite: {val}"

    def test_b76_greeks_no_nan(self):
        g = b76_greeks(100, 100, 1.0, 0.05, 0.20)
        for key, val in g.items():
            if isinstance(val, (int, float)):
                assert math.isfinite(val), f"{key} is not finite: {val}"

    def test_bachelier_greeks_no_nan(self):
        g = bachelier_greeks(100, 100, 1.0, 0.0, 20.0)
        for key, val in g.items():
            if isinstance(val, (int, float)):
                assert math.isfinite(val), f"{key} is not finite: {val}"


class TestDispatcherRoundTrip:

    def test_bs_dispatch(self):
        result = dispatch_price({
            "model": "bs", "S": 100, "K": 100, "T": 1.0,
            "r": 0.05, "sigma": 0.20, "option_type": "call",
        })
        assert "price" in result

    def test_b76_dispatch(self):
        result = dispatch_price({
            "model": "black76", "F": 100, "K": 100, "T": 1.0,
            "r": 0.05, "sigma": 0.20, "option_type": "call",
        })
        assert "price" in result

    def test_bachelier_dispatch(self):
        result = dispatch_price({
            "model": "bachelier", "F": 100, "K": 100, "T": 1.0,
            "r": 0.0, "sigma_n": 20.0, "option_type": "call",
        })
        assert "price" in result

    def test_unknown_model(self):
        with pytest.raises(ValueError):
            dispatch_price({"model": "heston", "S": 100, "K": 100, "T": 1.0,
                            "r": 0.05, "sigma": 0.20})


class TestDispatcherGreeksAndIV:
    """Cover dispatcher.greeks and dispatcher.implied_vol paths."""

    def test_greeks_bs(self):
        from engine.dispatcher import greeks
        g = greeks({"model": "bs", "S": 100, "K": 100, "T": 1.0,
                    "r": 0.05, "sigma": 0.20, "option_type": "call"})
        assert "delta" in g

    def test_greeks_b76(self):
        from engine.dispatcher import greeks
        g = greeks({"model": "black76", "F": 100, "K": 100, "T": 1.0,
                    "r": 0.05, "sigma": 0.20, "option_type": "call"})
        assert "delta" in g

    def test_greeks_bachelier(self):
        from engine.dispatcher import greeks
        g = greeks({"model": "bachelier", "F": 100, "K": 100, "T": 1.0,
                    "r": 0.0, "sigma_n": 20.0, "option_type": "call"})
        assert "delta" in g

    def test_greeks_unknown_model(self):
        from engine.dispatcher import greeks
        with pytest.raises(ValueError):
            greeks({"model": "heston", "S": 100, "K": 100, "T": 1.0,
                    "r": 0.05, "sigma": 0.20})

    def test_implied_vol_bs(self):
        from engine.dispatcher import implied_vol
        result = implied_vol({
            "model": "bs", "S_or_F": 100, "K": 100, "T": 1.0,
            "r": 0.05, "market_price": 10.45, "option_type": "call",
        })
        assert result["converged"]

    def test_implied_vol_b76(self):
        from engine.dispatcher import implied_vol
        from engine.models.black76 import b76_price
        p = b76_price(100, 100, 1.0, 0.05, 0.25)
        result = implied_vol({
            "model": "black76", "S_or_F": 100, "K": 100, "T": 1.0,
            "r": 0.05, "market_price": p, "option_type": "call",
        })
        assert result["converged"]

    def test_implied_vol_bachelier(self):
        from engine.dispatcher import implied_vol
        from engine.models.bachelier import bachelier_price
        p = bachelier_price(100, 100, 1.0, 0.0, 20.0)
        result = implied_vol({
            "model": "bachelier", "S_or_F": 100, "K": 100, "T": 1.0,
            "r": 0.0, "market_price": p, "option_type": "call",
        })
        assert result["converged"]


class TestB76SafeValidation:
    """Additional B76 safe validation tests."""

    def test_negative_strike(self):
        from engine.models.black76 import b76_price_safe
        with pytest.raises(ValueError):
            b76_price_safe(100, -100, 1.0, 0.05, 0.20)

    def test_negative_time(self):
        from engine.models.black76 import b76_price_safe
        with pytest.raises(ValueError):
            b76_price_safe(100, 100, -0.1, 0.05, 0.20)

    def test_sigma_too_high(self):
        from engine.models.black76 import b76_price_safe
        with pytest.raises(ValueError):
            b76_price_safe(100, 100, 1.0, 0.05, 25.0)

    def test_invalid_option_type(self):
        from engine.models.black76 import b76_price_safe
        with pytest.raises(ValueError):
            b76_price_safe(100, 100, 1.0, 0.05, 0.20, option_type="straddle")

    def test_zero_vol_degenerate(self):
        from engine.models.black76 import b76_price_safe
        result = b76_price_safe(105, 100, 1.0, 0.05, 1e-7, "call")
        assert result["degenerate"] is True

    def test_put_at_expiry(self):
        from engine.models.black76 import b76_price_safe
        result = b76_price_safe(95, 100, 0.0, 0.05, 0.20, "put")
        assert result["degenerate"] is True
        assert result["price"] == 5.0


class TestBachelierSafeExtra:

    def test_invalid_option_type(self):
        from engine.models.bachelier import bachelier_price_safe
        with pytest.raises(ValueError):
            bachelier_price_safe(100, 100, 1.0, 0.0, 20.0, option_type="straddle")

    def test_degenerate_at_expiry(self):
        from engine.models.bachelier import bachelier_price_safe
        result = bachelier_price_safe(105, 100, 0.0, 0.0, 20.0, "call")
        assert result["degenerate"] is True
        assert abs(result["price"] - 5.0) < 0.01


class TestBSGreeksPut:

    def test_put_theta(self):
        """Cover put branch of theta formula."""
        g = bs_greeks(100, 100, 1.0, 0.05, 0.20, option_type="put")
        assert math.isfinite(g["theta"])

    def test_put_rho(self):
        g = bs_greeks(100, 100, 1.0, 0.05, 0.20, option_type="put")
        assert g["rho"] < 0

    def test_put_second_order(self):
        g = bs_greeks(100, 100, 1.0, 0.05, 0.20, option_type="put", second_order=True)
        assert "charm" in g


class TestB76GreeksPut:

    def test_put_theta(self):
        g = b76_greeks(100, 100, 1.0, 0.05, 0.20, option_type="put")
        assert math.isfinite(g["theta"])

    def test_put_second_order(self):
        g = b76_greeks(100, 100, 1.0, 0.05, 0.20, option_type="put", second_order=True)
        assert "vanna" in g
        assert "volga" in g


class TestIVSolverEdge:

    def test_unknown_model(self):
        from engine.iv_solver import solve_iv
        with pytest.raises(ValueError):
            solve_iv(100, 100, 1.0, 0.05, 5.0, model="heston")

    def test_bachelier_round_trip(self):
        from engine.iv_solver import solve_iv
        from engine.models.bachelier import bachelier_price
        sigma_n = 20.0
        p = bachelier_price(100, 100, 1.0, 0.0, sigma_n, "call")
        result = solve_iv(100, 100, 1.0, 0.0, p, model="bachelier")
        assert result["converged"]

    def test_batch_exception_handling(self):
        from engine.iv_solver import solve_iv_batch
        contracts = [
            {"S_or_F": 100, "K": 100, "T": 1.0, "r": 0.05,
             "market_price": 10.0, "option_type": "call", "model": "invalid"},
        ]
        results = solve_iv_batch(contracts)
        assert not results[0]["converged"]


class TestDispatcherKeyShapes:
    """All three models return consistent dict shapes."""

    def _bs_params(self):
        return {"model": "bs", "S": 100, "K": 100, "T": 1.0,
                "r": 0.05, "sigma": 0.20, "option_type": "call"}

    def _b76_params(self):
        return {"model": "black76", "F": 100, "K": 100, "T": 1.0,
                "r": 0.05, "sigma": 0.20, "option_type": "call"}

    def _bach_params(self):
        return {"model": "bachelier", "F": 100, "K": 100, "T": 1.0,
                "r": 0.0, "sigma_n": 20.0, "option_type": "call"}

    def test_price_keys_all_models(self):
        for params in [self._bs_params(), self._b76_params(), self._bach_params()]:
            result = dispatch_price(params)
            for key in ("price", "model", "intrinsic", "time_value"):
                assert key in result, f"{params['model']} missing key: {key}"
            assert isinstance(result["price"], float)

    def test_greeks_include_price(self):
        from engine.dispatcher import greeks
        for params in [self._bs_params(), self._b76_params(), self._bach_params()]:
            result = greeks(params)
            assert "price" in result
            assert "delta" in result
            assert "gamma" in result

    def test_parity_through_dispatcher(self):
        """PCP holds for all three models via dispatcher."""
        from engine.dispatcher import greeks
        from engine.parity import check_pcp_bs, check_pcp_b76, check_pcp_bachelier

        # BS
        c = dispatch_price({**self._bs_params(), "option_type": "call"})
        p = dispatch_price({**self._bs_params(), "option_type": "put"})
        assert check_pcp_bs(c["price"], p["price"], 100, 100, 1.0, 0.05)["holds"]

        # B76
        c = dispatch_price({**self._b76_params(), "option_type": "call"})
        p = dispatch_price({**self._b76_params(), "option_type": "put"})
        assert check_pcp_b76(c["price"], p["price"], 100, 100, 1.0, 0.05)["holds"]

        # Bachelier
        c = dispatch_price({**self._bach_params(), "option_type": "call"})
        p = dispatch_price({**self._bach_params(), "option_type": "put"})
        assert check_pcp_bachelier(c["price"], p["price"], 100, 100, 1.0, 0.0)["holds"]


class TestGreekInvariants:
    """Fundamental properties that must hold for all valid params."""

    PARAM_SETS = [
        # (model, params_call, params_put)
        ("bs", {"S": 100, "K": 100, "T": 1.0, "r": 0.05, "sigma": 0.20},
               {"S": 100, "K": 100, "T": 1.0, "r": 0.05, "sigma": 0.20}),
        ("bs", {"S": 100, "K": 120, "T": 0.5, "r": 0.03, "sigma": 0.25, "q": 0.02},
               {"S": 100, "K": 120, "T": 0.5, "r": 0.03, "sigma": 0.25, "q": 0.02}),
        ("bs", {"S": 110, "K": 100, "T": 0.25, "r": 0.04, "sigma": 0.15},
               {"S": 110, "K": 100, "T": 0.25, "r": 0.04, "sigma": 0.15}),
    ]

    def test_call_delta_bounds(self):
        """0 < delta(call) < 1 for all valid params."""
        for _, params, _ in self.PARAM_SETS:
            g = bs_greeks(**params, option_type="call")
            assert 0 < g["delta"] < 1, f"call delta={g['delta']} out of (0,1)"

    def test_put_delta_bounds(self):
        """-1 < delta(put) < 0 for all valid params."""
        for _, _, params in self.PARAM_SETS:
            g = bs_greeks(**params, option_type="put")
            assert -1 < g["delta"] < 0, f"put delta={g['delta']} out of (-1,0)"

    def test_gamma_positive(self):
        """Gamma > 0 for all valid params and option types."""
        for _, params, _ in self.PARAM_SETS:
            for ot in ("call", "put"):
                g = bs_greeks(**params, option_type=ot)
                assert g["gamma"] > 0, f"{ot} gamma={g['gamma']} is not positive"

    def test_vega_positive(self):
        """Vega > 0 for all valid params and option types."""
        for _, params, _ in self.PARAM_SETS:
            for ot in ("call", "put"):
                g = bs_greeks(**params, option_type=ot)
                assert g["vega"] > 0, f"{ot} vega={g['vega']} is not positive"

    def test_theta_negative_atm(self):
        """ATM theta should be negative (time decay)."""
        g = bs_greeks(100, 100, 1.0, 0.05, 0.20, option_type="call")
        assert g["theta"] < 0
        g = bs_greeks(100, 100, 1.0, 0.05, 0.20, option_type="put")
        assert g["theta"] < 0

    def test_all_greeks_finite(self):
        """No NaN/inf in any Greek across all models."""
        from engine.dispatcher import greeks

        params_list = [
            {"model": "bs", "S": 100, "K": 100, "T": 1.0, "r": 0.05,
             "sigma": 0.20, "option_type": "call"},
            {"model": "black76", "F": 100, "K": 100, "T": 1.0, "r": 0.05,
             "sigma": 0.20, "option_type": "call"},
            {"model": "bachelier", "F": 100, "K": 100, "T": 1.0, "r": 0.0,
             "sigma_n": 20.0, "option_type": "call"},
        ]
        for params in params_list:
            result = greeks(params)
            for key, val in result.items():
                if isinstance(val, float):
                    assert math.isfinite(val), \
                        f"{params['model']}.{key} is not finite: {val}"

    def test_b76_delta_bounds(self):
        """B76 delta bounds (discounted, but still bounded)."""
        g = b76_greeks(100, 100, 1.0, 0.05, 0.20, "call")
        assert 0 < g["delta"] < 1
        g = b76_greeks(100, 100, 1.0, 0.05, 0.20, "put")
        assert -1 < g["delta"] < 0

    def test_b76_gamma_vega_positive(self):
        g = b76_greeks(100, 100, 1.0, 0.05, 0.20, "call")
        assert g["gamma"] > 0
        assert g["vega"] > 0

    def test_bachelier_delta_bounds(self):
        g = bachelier_greeks(100, 100, 1.0, 0.0, 20.0, "call")
        assert 0 < g["delta"] < 1
        g = bachelier_greeks(100, 100, 1.0, 0.0, 20.0, "put")
        assert -1 < g["delta"] < 0

    def test_bachelier_gamma_vega_positive(self):
        g = bachelier_greeks(100, 100, 1.0, 0.0, 20.0, "call")
        assert g["gamma"] > 0
        assert g["vega"] > 0


class TestNaNInfInputs:
    """NaN and inf must be rejected before any math runs."""

    @pytest.mark.parametrize("bad_val", [
        float("nan"), float("inf"), float("-inf")
    ])
    def test_bs_rejects_nan_inf_spot(self, bad_val):
        with pytest.raises(ValueError, match="finite"):
            bs_price_safe(S=bad_val, K=100, T=1.0, r=0.05, sigma=0.20)

    @pytest.mark.parametrize("bad_val", [
        float("nan"), float("inf"), float("-inf")
    ])
    def test_bs_rejects_nan_inf_sigma(self, bad_val):
        with pytest.raises(ValueError, match="finite"):
            bs_price_safe(S=100, K=100, T=1.0, r=0.05, sigma=bad_val)

    @pytest.mark.parametrize("bad_val", [
        float("nan"), float("inf"), float("-inf")
    ])
    def test_bs_rejects_nan_inf_T(self, bad_val):
        with pytest.raises(ValueError, match="finite"):
            bs_price_safe(S=100, K=100, T=bad_val, r=0.05, sigma=0.20)

    def test_b76_rejects_nan_F(self):
        with pytest.raises(ValueError, match="finite"):
            b76_price_safe(F=float("nan"), K=100, T=1.0, r=0.05, sigma=0.20)

    def test_bachelier_rejects_inf_sigma_n(self):
        with pytest.raises(ValueError, match="finite"):
            bachelier_price_safe(F=100, K=100, T=1.0, r=0.0,
                                 sigma_n=float("inf"))

    def test_iv_solver_rejects_nan_market_price(self):
        result = solve_iv(S_or_F=100, K=100, T=1.0, r=0.05,
                          market_price=float("nan"), model="bs")
        assert result["converged"] is False
        assert result["error"] is not None

    def test_iv_solver_rejects_inf_spot(self):
        with pytest.raises(ValueError, match="finite"):
            solve_iv(S_or_F=float("inf"), K=100, T=1.0, r=0.05,
                     market_price=5.0, model="bs")

    def test_greeks_rejects_nan_inputs(self):
        """bs_greeks now has its own finite guard."""
        with pytest.raises(ValueError, match="finite"):
            bs_greeks(S=float("nan"), K=100, T=1.0, r=0.05, sigma=0.20)

    def test_b76_greeks_rejects_nan(self):
        with pytest.raises(ValueError, match="finite"):
            b76_greeks(F=float("nan"), K=100, T=1.0, r=0.05, sigma=0.20)

    def test_bachelier_greeks_rejects_nan(self):
        with pytest.raises(ValueError, match="finite"):
            bachelier_greeks(F=float("inf"), K=100, T=1.0, r=0.0, sigma_n=20.0)


class TestDegenerateGreeks:
    """Greeks at T=0 or sigma=0 must return finite degenerate values."""

    def test_bs_greeks_at_expiry_itm_call(self):
        g = bs_greeks(S=110, K=100, T=0.0, r=0.05,
                      sigma=0.20, option_type="call")
        assert math.isfinite(g["delta"])
        assert math.isfinite(g["gamma"])
        assert math.isfinite(g["theta"])
        assert math.isfinite(g["vega"])
        assert g["delta"] == 1.0
        assert g["gamma"] == 0.0
        assert g["vega"] == 0.0
        assert g["degenerate"] is True

    def test_bs_greeks_at_expiry_otm_call(self):
        g = bs_greeks(S=90, K=100, T=0.0, r=0.05,
                      sigma=0.20, option_type="call")
        assert math.isfinite(g["delta"])
        assert g["delta"] == 0.0
        assert g["price"] == 0.0
        assert g["degenerate"] is True

    def test_bs_greeks_at_expiry_itm_put(self):
        g = bs_greeks(S=90, K=100, T=0.0, r=0.05,
                      sigma=0.20, option_type="put")
        assert g["delta"] == -1.0
        assert g["degenerate"] is True

    def test_bs_greeks_zero_vol(self):
        g = bs_greeks(S=105, K=100, T=1.0, r=0.05,
                      sigma=1e-8, option_type="call")
        for key, val in g.items():
            if isinstance(val, float):
                assert math.isfinite(val), \
                    f"Non-finite value for {key}: {val}"
        assert g["degenerate"] is True

    def test_b76_greeks_at_expiry(self):
        g = b76_greeks(F=105, K=100, T=0.0, r=0.05, sigma=0.20,
                       option_type="call")
        for key, val in g.items():
            if isinstance(val, float):
                assert math.isfinite(val), f"b76_greeks.{key} not finite"
        assert g["degenerate"] is True
        assert g["delta"] == 1.0

    def test_bachelier_greeks_at_expiry(self):
        g = bachelier_greeks(F=105, K=100, T=0.0, r=0.0, sigma_n=20.0,
                             option_type="call")
        for key, val in g.items():
            if isinstance(val, float):
                assert math.isfinite(val), f"bachelier_greeks.{key} not finite"
        assert g["degenerate"] is True

    def test_dispatcher_greeks_at_expiry(self):
        result = dispatcher.greeks({
            "model": "bs", "S": 110, "K": 100, "T": 0.0,
            "r": 0.05, "sigma": 0.20, "option_type": "call"
        })
        assert "delta" in result
        for key, val in result.items():
            if isinstance(val, float):
                assert math.isfinite(val), \
                    f"dispatcher.greeks returned non-finite {key}: {val}"
