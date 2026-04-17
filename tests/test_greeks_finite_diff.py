"""Finite difference validation of all Greeks across all models.

Central differences are the ground truth — if the analytical Greek doesn't
match the numerical derivative, the formula is wrong, full stop.
"""

import pytest
import numpy as np

from engine.models.black_scholes import bs_price, bs_greeks
from engine.models.black76 import b76_price, b76_greeks
from engine.models.bachelier import bachelier_price, bachelier_greeks

# ---------- Parameter sets ----------

PARAMS_ATM = {"S": 100, "K": 100, "T": 1.0, "r": 0.05, "sigma": 0.20, "q": 0.0}
PARAMS_OTM = {"S": 100, "K": 120, "T": 0.5, "r": 0.03, "sigma": 0.25, "q": 0.02}
PARAMS_ITM = {"S": 110, "K": 100, "T": 0.25, "r": 0.04, "sigma": 0.15, "q": 0.01}
PARAMS_SHORT = {"S": 100, "K": 100, "T": 0.05, "r": 0.05, "sigma": 0.30, "q": 0.0}

ALL_BS_PARAMS = [PARAMS_ATM, PARAMS_OTM, PARAMS_ITM, PARAMS_SHORT]
PARAM_IDS = ["atm", "otm", "itm", "short"]


# ---------- Black-Scholes finite difference helpers ----------

def _bs_numerical_delta(p, ot):
    h = 0.01
    up = bs_price(p["S"] + h, p["K"], p["T"], p["r"], p["sigma"], p["q"], ot)
    dn = bs_price(p["S"] - h, p["K"], p["T"], p["r"], p["sigma"], p["q"], ot)
    return (up - dn) / (2 * h)


def _bs_numerical_gamma(p, ot):
    h = 0.01
    up = bs_price(p["S"] + h, p["K"], p["T"], p["r"], p["sigma"], p["q"], ot)
    mid = bs_price(p["S"], p["K"], p["T"], p["r"], p["sigma"], p["q"], ot)
    dn = bs_price(p["S"] - h, p["K"], p["T"], p["r"], p["sigma"], p["q"], ot)
    return (up - 2 * mid + dn) / (h ** 2)


def _bs_numerical_vega(p, ot):
    h = 0.0001
    up = bs_price(p["S"], p["K"], p["T"], p["r"], p["sigma"] + h, p["q"], ot)
    dn = bs_price(p["S"], p["K"], p["T"], p["r"], p["sigma"] - h, p["q"], ot)
    return (up - dn) / (2 * h) / 100


def _bs_numerical_theta(p, ot):
    h = 1 / 365
    up = bs_price(p["S"], p["K"], p["T"] + h, p["r"], p["sigma"], p["q"], ot)
    dn = bs_price(p["S"], p["K"], p["T"] - h, p["r"], p["sigma"], p["q"], ot)
    return (up - dn) / (2 * h) * (-1 / 365)


def _bs_numerical_rho(p, ot):
    h = 0.0001
    up = bs_price(p["S"], p["K"], p["T"], p["r"] + h, p["sigma"], p["q"], ot)
    dn = bs_price(p["S"], p["K"], p["T"], p["r"] - h, p["sigma"], p["q"], ot)
    return (up - dn) / (2 * h) / 100


class TestBSGreeksFiniteDiff:
    """Validate BS Greeks via central differences."""

    @pytest.mark.parametrize("params", ALL_BS_PARAMS, ids=PARAM_IDS)
    @pytest.mark.parametrize("ot", ["call", "put"])
    def test_delta(self, params, ot):
        g = bs_greeks(params["S"], params["K"], params["T"], params["r"],
                      params["sigma"], params["q"], ot)
        num = _bs_numerical_delta(params, ot)
        assert abs(g["delta"] - num) < 1e-4, f"delta: {g['delta']} vs {num}"

    @pytest.mark.parametrize("params", ALL_BS_PARAMS, ids=PARAM_IDS)
    @pytest.mark.parametrize("ot", ["call", "put"])
    def test_gamma(self, params, ot):
        g = bs_greeks(params["S"], params["K"], params["T"], params["r"],
                      params["sigma"], params["q"], ot)
        num = _bs_numerical_gamma(params, ot)
        assert abs(g["gamma"] - num) < 1e-4, f"gamma: {g['gamma']} vs {num}"

    @pytest.mark.parametrize("params", ALL_BS_PARAMS, ids=PARAM_IDS)
    @pytest.mark.parametrize("ot", ["call", "put"])
    def test_vega(self, params, ot):
        g = bs_greeks(params["S"], params["K"], params["T"], params["r"],
                      params["sigma"], params["q"], ot)
        num = _bs_numerical_vega(params, ot)
        assert abs(g["vega"] - num) < 1e-5, f"vega: {g['vega']} vs {num}"

    @pytest.mark.parametrize("params", ALL_BS_PARAMS, ids=PARAM_IDS)
    @pytest.mark.parametrize("ot", ["call", "put"])
    def test_theta(self, params, ot):
        g = bs_greeks(params["S"], params["K"], params["T"], params["r"],
                      params["sigma"], params["q"], ot)
        num = _bs_numerical_theta(params, ot)
        tol = 5e-4 if params is PARAMS_SHORT else 1e-5
        assert abs(g["theta"] - num) < tol, f"theta: {g['theta']} vs {num}"

    @pytest.mark.parametrize("params", ALL_BS_PARAMS, ids=PARAM_IDS)
    @pytest.mark.parametrize("ot", ["call", "put"])
    def test_rho(self, params, ot):
        g = bs_greeks(params["S"], params["K"], params["T"], params["r"],
                      params["sigma"], params["q"], ot)
        num = _bs_numerical_rho(params, ot)
        assert abs(g["rho"] - num) < 1e-5, f"rho: {g['rho']} vs {num}"


class TestBSSecondOrderFiniteDiff:
    """Validate second-order BS Greeks via central differences."""

    @pytest.mark.parametrize("params", ALL_BS_PARAMS, ids=PARAM_IDS)
    @pytest.mark.parametrize("ot", ["call", "put"])
    def test_vanna(self, params, ot):
        """vanna = d(delta)/d(sigma)"""
        h = 0.001
        g = bs_greeks(params["S"], params["K"], params["T"], params["r"],
                      params["sigma"], params["q"], ot, second_order=True)
        d_up = bs_greeks(params["S"], params["K"], params["T"], params["r"],
                         params["sigma"] + h, params["q"], ot)["delta"]
        d_dn = bs_greeks(params["S"], params["K"], params["T"], params["r"],
                         params["sigma"] - h, params["q"], ot)["delta"]
        num = (d_up - d_dn) / (2 * h)
        assert abs(g["vanna"] - num) < 1e-3, f"vanna: {g['vanna']} vs {num}"

    @pytest.mark.parametrize("params", ALL_BS_PARAMS, ids=PARAM_IDS)
    @pytest.mark.parametrize("ot", ["call", "put"])
    def test_volga(self, params, ot):
        """volga = d(vega_raw)/d(sigma) = d²V/dsigma²"""
        h = 0.001
        g = bs_greeks(params["S"], params["K"], params["T"], params["r"],
                      params["sigma"], params["q"], ot, second_order=True)
        v_up = bs_greeks(params["S"], params["K"], params["T"], params["r"],
                         params["sigma"] + h, params["q"], ot)["vega"] * 100
        v_dn = bs_greeks(params["S"], params["K"], params["T"], params["r"],
                         params["sigma"] - h, params["q"], ot)["vega"] * 100
        num = (v_up - v_dn) / (2 * h)
        assert abs(g["volga"] - num) < 1e-2, f"volga: {g['volga']} vs {num}"

    @pytest.mark.parametrize("params", ALL_BS_PARAMS, ids=PARAM_IDS)
    @pytest.mark.parametrize("ot", ["call", "put"])
    def test_charm(self, params, ot):
        """charm = d(delta)/d(T)"""
        h = 1 / 365
        g = bs_greeks(params["S"], params["K"], params["T"], params["r"],
                      params["sigma"], params["q"], ot, second_order=True)
        d_up = bs_greeks(params["S"], params["K"], params["T"] + h, params["r"],
                         params["sigma"], params["q"], ot)["delta"]
        d_dn = bs_greeks(params["S"], params["K"], params["T"] - h, params["r"],
                         params["sigma"], params["q"], ot)["delta"]
        num = (d_up - d_dn) / (2 * h)
        tol = 5e-3 if params is PARAMS_SHORT else 1e-3
        assert abs(g["charm"] - num) < tol, f"charm: {g['charm']} vs {num}"


# ---------- Black 76 finite difference helpers ----------

B76_ATM = {"F": 100, "K": 100, "T": 1.0, "r": 0.05, "sigma": 0.20}
B76_OTM = {"F": 100, "K": 120, "T": 0.5, "r": 0.03, "sigma": 0.25}
B76_ITM = {"F": 110, "K": 100, "T": 0.25, "r": 0.04, "sigma": 0.15}
B76_SHORT = {"F": 100, "K": 100, "T": 0.05, "r": 0.05, "sigma": 0.30}

ALL_B76_PARAMS = [B76_ATM, B76_OTM, B76_ITM, B76_SHORT]
B76_IDS = ["b76_atm", "b76_otm", "b76_itm", "b76_short"]


class TestB76GreeksFiniteDiff:
    """Validate B76 Greeks via central differences."""

    @pytest.mark.parametrize("params", ALL_B76_PARAMS, ids=B76_IDS)
    @pytest.mark.parametrize("ot", ["call", "put"])
    def test_delta(self, params, ot):
        h = 0.01
        g = b76_greeks(params["F"], params["K"], params["T"], params["r"],
                       params["sigma"], ot)
        up = b76_price(params["F"] + h, params["K"], params["T"], params["r"],
                       params["sigma"], ot)
        dn = b76_price(params["F"] - h, params["K"], params["T"], params["r"],
                       params["sigma"], ot)
        num = (up - dn) / (2 * h)
        assert abs(g["delta"] - num) < 1e-4, f"delta: {g['delta']} vs {num}"

    @pytest.mark.parametrize("params", ALL_B76_PARAMS, ids=B76_IDS)
    @pytest.mark.parametrize("ot", ["call", "put"])
    def test_gamma(self, params, ot):
        h = 0.01
        g = b76_greeks(params["F"], params["K"], params["T"], params["r"],
                       params["sigma"], ot)
        up = b76_price(params["F"] + h, params["K"], params["T"], params["r"],
                       params["sigma"], ot)
        mid = b76_price(params["F"], params["K"], params["T"], params["r"],
                        params["sigma"], ot)
        dn = b76_price(params["F"] - h, params["K"], params["T"], params["r"],
                       params["sigma"], ot)
        num = (up - 2 * mid + dn) / (h ** 2)
        assert abs(g["gamma"] - num) < 1e-4, f"gamma: {g['gamma']} vs {num}"

    @pytest.mark.parametrize("params", ALL_B76_PARAMS, ids=B76_IDS)
    @pytest.mark.parametrize("ot", ["call", "put"])
    def test_vega(self, params, ot):
        h = 0.0001
        g = b76_greeks(params["F"], params["K"], params["T"], params["r"],
                       params["sigma"], ot)
        up = b76_price(params["F"], params["K"], params["T"], params["r"],
                       params["sigma"] + h, ot)
        dn = b76_price(params["F"], params["K"], params["T"], params["r"],
                       params["sigma"] - h, ot)
        num = (up - dn) / (2 * h) / 100
        assert abs(g["vega"] - num) < 1e-5, f"vega: {g['vega']} vs {num}"

    @pytest.mark.parametrize("params", ALL_B76_PARAMS, ids=B76_IDS)
    @pytest.mark.parametrize("ot", ["call", "put"])
    def test_theta(self, params, ot):
        h = 1 / 365
        g = b76_greeks(params["F"], params["K"], params["T"], params["r"],
                       params["sigma"], ot)
        up = b76_price(params["F"], params["K"], params["T"] + h, params["r"],
                       params["sigma"], ot)
        dn = b76_price(params["F"], params["K"], params["T"] - h, params["r"],
                       params["sigma"], ot)
        num = (up - dn) / (2 * h) * (-1 / 365)
        tol = 5e-4 if params is B76_SHORT else 1e-5
        assert abs(g["theta"] - num) < tol, f"theta: {g['theta']} vs {num}"

    @pytest.mark.parametrize("params", ALL_B76_PARAMS, ids=B76_IDS)
    @pytest.mark.parametrize("ot", ["call", "put"])
    def test_rho(self, params, ot):
        h = 0.0001
        g = b76_greeks(params["F"], params["K"], params["T"], params["r"],
                       params["sigma"], ot)
        up = b76_price(params["F"], params["K"], params["T"], params["r"] + h,
                       params["sigma"], ot)
        dn = b76_price(params["F"], params["K"], params["T"], params["r"] - h,
                       params["sigma"], ot)
        num = (up - dn) / (2 * h) / 100
        assert abs(g["rho"] - num) < 1e-5, f"rho: {g['rho']} vs {num}"


# ---------- B76 second-order finite difference ----------

B76_2ND_ATM = {"F": 100, "K": 100, "T": 1.0, "r": 0.05, "sigma": 0.20}
B76_2ND_OTM = {"F": 100, "K": 120, "T": 0.5, "r": 0.03, "sigma": 0.25}
B76_2ND_ITM = {"F": 110, "K": 100, "T": 0.25, "r": 0.04, "sigma": 0.15}

ALL_B76_2ND = [B76_2ND_ATM, B76_2ND_OTM, B76_2ND_ITM]
B76_2ND_IDS = ["b76_2nd_atm", "b76_2nd_otm", "b76_2nd_itm"]


class TestB76SecondOrderFiniteDiff:
    """Validate B76 vanna, volga, charm via central differences."""

    @pytest.mark.parametrize("params", ALL_B76_2ND, ids=B76_2ND_IDS)
    @pytest.mark.parametrize("ot", ["call", "put"])
    def test_vanna(self, params, ot):
        """vanna = d(delta)/d(sigma)"""
        h = 0.001
        g = b76_greeks(params["F"], params["K"], params["T"], params["r"],
                       params["sigma"], ot, second_order=True)
        d_up = b76_greeks(params["F"], params["K"], params["T"], params["r"],
                          params["sigma"] + h, ot)["delta"]
        d_dn = b76_greeks(params["F"], params["K"], params["T"], params["r"],
                          params["sigma"] - h, ot)["delta"]
        num = (d_up - d_dn) / (2 * h)
        assert abs(g["vanna"] - num) < 1e-3, f"vanna: {g['vanna']} vs {num}"

    @pytest.mark.parametrize("params", ALL_B76_2ND, ids=B76_2ND_IDS)
    @pytest.mark.parametrize("ot", ["call", "put"])
    def test_volga(self, params, ot):
        """volga = d(vega_raw)/d(sigma)"""
        h = 0.001
        g = b76_greeks(params["F"], params["K"], params["T"], params["r"],
                       params["sigma"], ot, second_order=True)
        v_up = b76_greeks(params["F"], params["K"], params["T"], params["r"],
                          params["sigma"] + h, ot)["vega"] * 100
        v_dn = b76_greeks(params["F"], params["K"], params["T"], params["r"],
                          params["sigma"] - h, ot)["vega"] * 100
        num = (v_up - v_dn) / (2 * h)
        assert abs(g["volga"] - num) < 1e-2, f"volga: {g['volga']} vs {num}"

    @pytest.mark.parametrize("params", ALL_B76_2ND, ids=B76_2ND_IDS)
    @pytest.mark.parametrize("ot", ["call", "put"])
    def test_charm(self, params, ot):
        """charm = d(delta)/d(T)"""
        h = 1 / 365
        g = b76_greeks(params["F"], params["K"], params["T"], params["r"],
                       params["sigma"], ot, second_order=True)
        d_up = b76_greeks(params["F"], params["K"], params["T"] + h,
                          params["r"], params["sigma"], ot)["delta"]
        d_dn = b76_greeks(params["F"], params["K"], params["T"] - h,
                          params["r"], params["sigma"], ot)["delta"]
        num = (d_up - d_dn) / (2 * h)
        assert abs(g["charm"] - num) < 1e-3, f"charm: {g['charm']} vs {num}"

    def test_second_order_keys_present(self):
        g = b76_greeks(100, 100, 1.0, 0.05, 0.20, "call", second_order=True)
        assert "vanna" in g
        assert "volga" in g
        assert "charm" in g

    def test_second_order_keys_absent_by_default(self):
        g = b76_greeks(100, 100, 1.0, 0.05, 0.20, "call")
        assert "charm" not in g

    def test_second_order_all_finite(self):
        import math
        for ot in ["call", "put"]:
            g = b76_greeks(100, 100, 1.0, 0.05, 0.20, ot, second_order=True)
            for k, v in g.items():
                if isinstance(v, float):
                    assert math.isfinite(v), f"{ot} {k} not finite: {v}"


# ---------- Bachelier finite difference ----------

BACH_ATM = {"F": 100, "K": 100, "T": 1.0, "r": 0.03, "sigma_n": 20.0}
BACH_OTM = {"F": 100, "K": 120, "T": 0.5, "r": 0.02, "sigma_n": 15.0}
BACH_ITM = {"F": 110, "K": 100, "T": 0.25, "r": 0.04, "sigma_n": 10.0}
BACH_SHORT = {"F": 100, "K": 100, "T": 0.05, "r": 0.05, "sigma_n": 25.0}

ALL_BACH_PARAMS = [BACH_ATM, BACH_OTM, BACH_ITM, BACH_SHORT]
BACH_IDS = ["bach_atm", "bach_otm", "bach_itm", "bach_short"]


class TestBachelierGreeksFiniteDiff:
    """Validate Bachelier Greeks via central differences."""

    @pytest.mark.parametrize("params", ALL_BACH_PARAMS, ids=BACH_IDS)
    @pytest.mark.parametrize("ot", ["call", "put"])
    def test_delta(self, params, ot):
        h = 0.01
        g = bachelier_greeks(params["F"], params["K"], params["T"], params["r"],
                             params["sigma_n"], ot)
        up = bachelier_price(params["F"] + h, params["K"], params["T"], params["r"],
                             params["sigma_n"], ot)
        dn = bachelier_price(params["F"] - h, params["K"], params["T"], params["r"],
                             params["sigma_n"], ot)
        num = (up - dn) / (2 * h)
        assert abs(g["delta"] - num) < 1e-4, f"delta: {g['delta']} vs {num}"

    @pytest.mark.parametrize("params", ALL_BACH_PARAMS, ids=BACH_IDS)
    @pytest.mark.parametrize("ot", ["call", "put"])
    def test_gamma(self, params, ot):
        h = 0.01
        g = bachelier_greeks(params["F"], params["K"], params["T"], params["r"],
                             params["sigma_n"], ot)
        up = bachelier_price(params["F"] + h, params["K"], params["T"], params["r"],
                             params["sigma_n"], ot)
        mid = bachelier_price(params["F"], params["K"], params["T"], params["r"],
                              params["sigma_n"], ot)
        dn = bachelier_price(params["F"] - h, params["K"], params["T"], params["r"],
                             params["sigma_n"], ot)
        num = (up - 2 * mid + dn) / (h ** 2)
        assert abs(g["gamma"] - num) < 1e-4, f"gamma: {g['gamma']} vs {num}"

    @pytest.mark.parametrize("params", ALL_BACH_PARAMS, ids=BACH_IDS)
    @pytest.mark.parametrize("ot", ["call", "put"])
    def test_vega(self, params, ot):
        h = 0.01  # Normal vol uses larger h since units are in price terms
        g = bachelier_greeks(params["F"], params["K"], params["T"], params["r"],
                             params["sigma_n"], ot)
        up = bachelier_price(params["F"], params["K"], params["T"], params["r"],
                             params["sigma_n"] + h, ot)
        dn = bachelier_price(params["F"], params["K"], params["T"], params["r"],
                             params["sigma_n"] - h, ot)
        num = (up - dn) / (2 * h) / 100
        assert abs(g["vega"] - num) < 1e-5, f"vega: {g['vega']} vs {num}"

    @pytest.mark.parametrize("params", ALL_BACH_PARAMS, ids=BACH_IDS)
    @pytest.mark.parametrize("ot", ["call", "put"])
    def test_theta(self, params, ot):
        h = 1 / 365
        g = bachelier_greeks(params["F"], params["K"], params["T"], params["r"],
                             params["sigma_n"], ot)
        up = bachelier_price(params["F"], params["K"], params["T"] + h, params["r"],
                             params["sigma_n"], ot)
        dn = bachelier_price(params["F"], params["K"], params["T"] - h, params["r"],
                             params["sigma_n"], ot)
        num = (up - dn) / (2 * h) * (-1 / 365)
        tol = 5e-4 if params is BACH_SHORT else 1e-5
        assert abs(g["theta"] - num) < tol, f"theta: {g['theta']} vs {num}"
