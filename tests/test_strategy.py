"""Tests for multi-leg strategy analytics."""

import math
import pytest

from engine.models.black_scholes import bs_price
from engine.analytics.strategy import (
    StrategyLeg, strategy_pnl, build_named_strategy, NAMED_STRATEGIES,
)

BASE = {"S": 100, "K": 100, "T": 1.0, "sigma": 0.20, "r": 0.05, "q": 0.0}


class TestStrategyPnL:

    def test_long_call_breakeven(self):
        leg = StrategyLeg(K=100, T=1.0, option_type="call",
                          position=+1, sigma=0.20)
        result = strategy_pnl(legs=[leg], S=100, r=0.05, q=0.0)
        premium = bs_price(S=100, K=100, T=1.0, r=0.05, sigma=0.20)
        expected_be = 100 + premium
        assert len(result["breakevens"]) == 1
        assert abs(result["breakevens"][0] - expected_be) < 0.10

    def test_long_put_breakeven(self):
        leg = StrategyLeg(K=100, T=1.0, option_type="put",
                          position=+1, sigma=0.20)
        result = strategy_pnl(legs=[leg], S=100, r=0.05, q=0.0)
        premium = bs_price(S=100, K=100, T=1.0, r=0.05, sigma=0.20,
                           option_type="put")
        expected_be = 100 - premium
        assert len(result["breakevens"]) == 1
        assert abs(result["breakevens"][0] - expected_be) < 0.10

    def test_straddle_two_breakevens(self):
        result = build_named_strategy("straddle", **BASE)
        assert len(result["breakevens"]) == 2
        be_lo, be_hi = result["breakevens"]
        assert abs((100 - be_lo) - (be_hi - 100)) < 0.20

    def test_bull_call_spread_bounded(self):
        legs = [
            StrategyLeg(K=100, T=1.0, option_type="call", position=+1, sigma=0.20),
            StrategyLeg(K=105, T=1.0, option_type="call", position=-1, sigma=0.20),
        ]
        result = strategy_pnl(legs=legs, S=100, r=0.05, q=0.0)
        assert isinstance(result["max_profit"], float)
        assert isinstance(result["max_loss"], float)
        assert result["max_profit_bounded"] is True
        assert result["max_loss_bounded"] is True
        assert result["max_profit"] < 5.0
        assert result["max_loss"] < 0

    def test_iron_condor_four_legs(self):
        result = build_named_strategy("iron_condor", **BASE)
        assert len(result["legs"]) == 4
        assert len(result["breakevens"]) == 2
        assert isinstance(result["max_profit"], float) and result["max_profit"] > 0
        assert isinstance(result["max_loss"], float) and result["max_loss"] < 0
        assert result["max_profit_bounded"] and result["max_loss_bounded"]

    def test_net_delta_long_call(self):
        leg = StrategyLeg(K=100, T=1.0, option_type="call",
                          position=+1, sigma=0.20)
        result = strategy_pnl(legs=[leg], S=100, r=0.05, q=0.0)
        assert abs(result["net_delta"] - 0.5) < 0.15

    def test_straddle_delta_formula(self):
        """ATM straddle net_delta = exp(-qT) * (2*N(d1) - 1)."""
        import numpy as np
        from scipy.stats import norm
        for q_val in [0.0, 0.02, 0.05]:
            S, K, T, r, sigma = 100, 100, 1.0, 0.05, 0.20
            result = build_named_strategy("straddle", S=S, K=K, T=T,
                                          sigma=sigma, r=r, q=q_val)
            d1 = (np.log(S / K) + (r - q_val + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
            expected = np.exp(-q_val * T) * (2 * norm.cdf(d1) - 1)
            assert abs(result["net_delta"] - expected) < 0.01, \
                f"q={q_val}: expected {expected:.4f}, got {result['net_delta']:.4f}"

    def test_straddle_delta_neutral_at_correct_q(self):
        """Delta-neutral requires q = r + 0.5*sigma^2, not q = r."""
        import numpy as np
        S, K, T, r, sigma = 100, 100, 1.0, 0.05, 0.20
        q_neutral = r + 0.5 * sigma**2  # = 0.07
        result = build_named_strategy("straddle", S=S, K=K, T=T,
                                      sigma=sigma, r=r, q=q_neutral)
        assert abs(result["net_delta"]) < 0.01, \
            f"Expected delta-neutral, got {result['net_delta']:.4f}"

    def test_straddle_delta_independent_verification(self):
        """Three independent computations must agree to 1e-4."""
        import numpy as np
        from scipy.stats import norm
        from engine.models.black_scholes import bs_greeks as _bsg
        S, K, T, r, sigma = 100, 100, 1.0, 0.05, 0.20
        for q in [0.0, 0.02, 0.05]:
            d1 = (np.log(S / K) + (r - q + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
            formula = np.exp(-q * T) * (2 * norm.cdf(d1) - 1)
            greeks_sum = (_bsg(S=S, K=K, T=T, r=r, sigma=sigma, q=q,
                               option_type="call")["delta"] +
                          _bsg(S=S, K=K, T=T, r=r, sigma=sigma, q=q,
                               option_type="put")["delta"])
            legs = [
                StrategyLeg(K=K, T=T, option_type="call", position=+1, sigma=sigma),
                StrategyLeg(K=K, T=T, option_type="put", position=+1, sigma=sigma),
            ]
            strat = strategy_pnl(legs=legs, S=S, r=r, q=q)["net_delta"]
            assert abs(formula - greeks_sum) < 1e-4
            assert abs(greeks_sum - strat) < 1e-4
            known = {0.0: 0.2736, 0.02: 0.1935, 0.05: 0.0757}[q]
            assert abs(formula - known) < 0.001

    def test_pnl_grid_monotone_long_call(self):
        leg = StrategyLeg(K=100, T=1.0, option_type="call",
                          position=+1, sigma=0.20)
        result = strategy_pnl(legs=[leg], S=100, r=0.05, q=0.0)
        pnls = [p["pnl"] for p in result["pnl_grid"]]
        for i in range(len(pnls) - 1):
            assert pnls[i] <= pnls[i + 1] + 1e-8

    def test_pnl_at_breakeven_near_zero(self):
        result = build_named_strategy("long_call", **BASE)
        for be in result["breakevens"]:
            nearest = min(result["pnl_grid"], key=lambda x: abs(x["S"] - be))
            # Grid spacing is ~1% of S, so interpolation error can be ~0.5
            assert abs(nearest["pnl"]) < 1.0

    def test_all_named_strategies_run(self):
        for name in NAMED_STRATEGIES:
            result = build_named_strategy(name, **BASE)
            assert "net_premium" in result
            assert "breakevens" in result

    def test_all_outputs_finite(self):
        result = build_named_strategy("straddle", **BASE)
        for key in ["net_premium", "net_delta", "net_gamma",
                    "net_theta", "net_vega"]:
            assert math.isfinite(result[key])
        for row in result["pnl_grid"]:
            assert math.isfinite(row["pnl"])

    def test_unknown_strategy_raises(self):
        with pytest.raises(ValueError, match="Unknown strategy"):
            build_named_strategy("flying_condor", **BASE)

    def test_custom_spot_range(self):
        leg = StrategyLeg(K=100, T=1.0, option_type="call",
                          position=+1, sigma=0.20)
        result = strategy_pnl(legs=[leg], S=100, r=0.05, q=0.0,
                              spot_range=(80, 120, 21))
        assert len(result["pnl_grid"]) == 21
        assert result["pnl_grid"][0]["S"] == 80.0
        assert result["pnl_grid"][-1]["S"] == 120.0

    def test_premium_paid_override(self):
        leg = StrategyLeg(K=100, T=1.0, option_type="call",
                          position=+1, sigma=0.20, premium_paid=5.0)
        result = strategy_pnl(legs=[leg], S=100, r=0.05, q=0.0)
        assert result["net_premium"] == 5.0


class TestMaxProfitLossTypes:

    def test_long_call_unbounded_profit(self):
        leg = StrategyLeg(K=100, T=1.0, option_type="call",
                          position=+1, sigma=0.20)
        result = strategy_pnl(legs=[leg], S=100, r=0.05, q=0.0)
        assert result["max_profit"] is None
        assert result["max_profit_bounded"] is False
        assert isinstance(result["max_loss"], float)
        assert result["max_loss_bounded"] is True

    def test_naked_short_call_unbounded_loss(self):
        leg = StrategyLeg(K=100, T=1.0, option_type="call",
                          position=-1, sigma=0.20)
        result = strategy_pnl(legs=[leg], S=100, r=0.05, q=0.0)
        assert result["max_loss"] is None
        assert result["max_loss_bounded"] is False
        assert isinstance(result["max_profit"], float)
        assert result["max_profit_bounded"] is True

    def test_type_never_string(self):
        for name in NAMED_STRATEGIES:
            result = build_named_strategy(name, **BASE)
            for field in ("max_profit", "max_loss"):
                val = result[field]
                assert val is None or isinstance(val, float), \
                    f"'{name}' {field} is {type(val).__name__}: {val!r}"


class TestStrategyCoverage:

    def test_crr_model_pricing(self):
        """Lines 55, 64: CRR routing in _price_one and _greeks_one."""
        leg = StrategyLeg(K=100, T=1.0, option_type="put",
                          position=+1, sigma=0.20)
        result = strategy_pnl(legs=[leg], S=100, r=0.05, q=0.0, model="crr")
        assert result["net_premium"] > 0
        assert result["net_delta"] < 0

    def test_calendar_spread(self):
        """Calendar spread uses T_offset."""
        result = build_named_strategy("calendar_spread",
                                      S=100, K=100, T=0.25,
                                      sigma=0.20, r=0.05, q=0.0)
        assert len(result["legs"]) == 2
        T_vals = [leg["T"] for leg in result["legs"]]
        assert T_vals[0] != T_vals[1]

    def test_strangle_K_offset(self):
        result = build_named_strategy("strangle", **BASE)
        strikes = [leg["K"] for leg in result["legs"]]
        assert strikes[0] != strikes[1]
