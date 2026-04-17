"""Tests for BAW American Greeks (finite difference)."""

import math
import pytest

from engine.models.baw import baw_greeks
from engine.models.black_scholes import bs_greeks

pytestmark = pytest.mark.filterwarnings("ignore::DeprecationWarning")


class TestBAWGreeks:

    BASE = {"K": 100, "T": 1.0, "r": 0.05, "sigma": 0.20, "q": 0.02}

    @pytest.mark.parametrize("S", [80, 100, 120])
    def test_delta_bounds_call(self, S):
        g = baw_greeks(S=S, option_type="call", **self.BASE)
        assert 0 < g["delta"] < 1, f"S={S}: delta={g['delta']}"

    @pytest.mark.parametrize("S", [80, 100, 120])
    def test_delta_bounds_put(self, S):
        g = baw_greeks(S=S, option_type="put", **self.BASE)
        # Deep ITM put (S=80) may have delta exactly -1.0 (exercise boundary)
        assert -1 <= g["delta"] < 0, f"S={S}: delta={g['delta']}"

    def test_gamma_positive(self):
        for ot in ["call", "put"]:
            g = baw_greeks(S=100, option_type=ot, **self.BASE)
            assert g["gamma"] > 0

    def test_vega_positive(self):
        for ot in ["call", "put"]:
            g = baw_greeks(S=100, option_type=ot, **self.BASE)
            assert g["vega"] > 0

    def test_theta_negative_call(self):
        g = baw_greeks(S=100, option_type="call", **self.BASE)
        assert g["theta"] < 0

    def test_all_finite(self):
        for ot in ["call", "put"]:
            g = baw_greeks(S=100, option_type=ot, **self.BASE)
            for key, val in g.items():
                if isinstance(val, float):
                    assert math.isfinite(val), f"{ot}.{key} not finite"

    def test_degenerate_at_expiry(self):
        g = baw_greeks(S=110, K=100, T=0.0, r=0.05,
                       sigma=0.20, q=0.02, option_type="call")
        assert g["degenerate"] is True
        for key, val in g.items():
            if isinstance(val, float):
                assert math.isfinite(val)

    def test_model_field(self):
        g = baw_greeks(S=100, option_type="call", **self.BASE)
        assert g["model"] == "baw_american"

    def test_nan_input_raises(self):
        with pytest.raises(ValueError, match="finite"):
            baw_greeks(S=float("nan"), K=100, T=1.0, r=0.05, sigma=0.20)
