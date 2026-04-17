"""Tests for dispatcher parameter validation."""

import pytest

from engine import dispatcher
from engine.validation import validate_params


class TestDispatcherValidation:

    # ── Missing required params ─────────────────────────────────────────
    def test_missing_sigma_raises(self):
        with pytest.raises(ValueError, match="sigma"):
            dispatcher.price({"model": "bs", "S": 100, "K": 100,
                              "T": 1.0, "r": 0.05})

    def test_missing_T_raises(self):
        with pytest.raises(ValueError, match="T"):
            dispatcher.price({"model": "bs", "S": 100, "K": 100,
                              "r": 0.05, "sigma": 0.20})

    def test_missing_market_price_raises(self):
        with pytest.raises(ValueError, match="market_price"):
            dispatcher.implied_vol({"model": "bs", "S_or_F": 100, "K": 100,
                                    "T": 1.0, "r": 0.05})

    # ── S vs F confusion ────────────────────────────────────────────────
    def test_b76_rejects_S_suggests_F(self):
        with pytest.raises(ValueError, match="forward price 'F'"):
            dispatcher.price({"model": "black76", "S": 100, "K": 100,
                              "T": 1.0, "r": 0.05, "sigma": 0.20})

    def test_bachelier_rejects_S_suggests_F(self):
        with pytest.raises(ValueError, match="forward price 'F'"):
            dispatcher.price({"model": "bachelier", "S": 100, "K": 100,
                              "T": 1.0, "r": 0.0, "sigma_n": 20.0})

    def test_b76_accepts_F(self):
        result = dispatcher.price({"model": "black76", "F": 100, "K": 100,
                                   "T": 1.0, "r": 0.05, "sigma": 0.20})
        assert "price" in result
        assert result["price"] > 0

    # ── Invalid model ────────────────────────────────────────────────────
    def test_unknown_model_raises(self):
        with pytest.raises(ValueError, match="Unknown model"):
            dispatcher.price({"model": "heston", "S": 100, "K": 100,
                              "T": 1.0, "r": 0.05, "sigma": 0.20})

    # ── Invalid option_type ──────────────────────────────────────────────
    def test_invalid_option_type_raises(self):
        with pytest.raises(ValueError, match="option_type"):
            dispatcher.price({"model": "bs", "S": 100, "K": 100, "T": 1.0,
                              "r": 0.05, "sigma": 0.20,
                              "option_type": "straddle"})

    # ── Defaults are applied correctly ───────────────────────────────────
    def test_q_defaults_to_zero_for_bs(self):
        result = dispatcher.price({"model": "bs", "S": 100, "K": 100,
                                   "T": 1.0, "r": 0.05, "sigma": 0.20})
        assert result["price"] > 0

    def test_option_type_defaults_to_call(self):
        result = dispatcher.price({"model": "bs", "S": 100, "K": 100,
                                   "T": 1.0, "r": 0.05, "sigma": 0.20})
        explicit = dispatcher.price({"model": "bs", "S": 100, "K": 100,
                                     "T": 1.0, "r": 0.05, "sigma": 0.20,
                                     "option_type": "call"})
        assert abs(result["price"] - explicit["price"]) < 1e-10

    # ── validate_params unit tests ────────────────────────────────────────
    def test_validate_params_returns_clean_dict(self):
        result = validate_params(
            {"S": 100, "K": 100, "T": 1.0, "r": 0.05, "sigma": 0.20},
            model="bs", operation="price"
        )
        assert result["model"] == "bs"
        assert result["q"] == 0.0
        assert result["option_type"] == "call"
        assert result["S"] == 100

    def test_validate_params_unknown_operation(self):
        with pytest.raises(ValueError, match="operation"):
            validate_params({"S": 100, "K": 100, "T": 1.0, "r": 0.05,
                             "sigma": 0.20},
                            model="bs", operation="surface")

    # ── Greeks validation ────────────────────────────────────────────────
    def test_greeks_missing_params_raises(self):
        with pytest.raises(ValueError, match="sigma"):
            dispatcher.greeks({"model": "bs", "S": 100, "K": 100,
                               "T": 1.0, "r": 0.05})

    def test_greeks_b76_rejects_S(self):
        with pytest.raises(ValueError, match="forward price 'F'"):
            dispatcher.greeks({"model": "black76", "S": 100, "K": 100,
                               "T": 1.0, "r": 0.05, "sigma": 0.20})

    # ── Implied vol validation ───────────────────────────────────────────
    def test_implied_vol_missing_S_or_F_raises(self):
        with pytest.raises(ValueError, match="S_or_F"):
            dispatcher.implied_vol({"model": "bs", "K": 100, "T": 1.0,
                                    "r": 0.05, "market_price": 10.0})

    # ── BAW dispatcher integration (deprecated, redirects to CRR) ──────
    def test_baw_price_via_dispatcher_emits_deprecation(self):
        import warnings
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            result = dispatcher.price({
                "model": "baw", "S": 100, "K": 100,
                "T": 1.0, "r": 0.05, "sigma": 0.20, "q": 0.02
            })
            assert any(issubclass(x.category, DeprecationWarning) for x in w)
        assert "price" in result
        assert result["price"] > 0
        # Redirected to CRR
        assert result["model"] == "crr_american"

    def test_baw_greeks_via_dispatcher_emits_deprecation(self):
        import warnings
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            result = dispatcher.greeks({
                "model": "baw", "S": 100, "K": 100,
                "T": 1.0, "r": 0.05, "sigma": 0.20, "q": 0.02,
                "option_type": "put"
            })
            assert any(issubclass(x.category, DeprecationWarning) for x in w)
        assert "delta" in result
        assert -1 < result["delta"] < 0

    def test_baw_iv_via_dispatcher_emits_deprecation(self):
        import warnings
        from engine.models.crr import crr_price
        # Use CRR price since BAW dispatcher now routes to CRR
        price = crr_price(S=100, K=100, T=1.0, r=0.05,
                          sigma=0.20, q=0.02, option_type="put", N=150)
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            result = dispatcher.implied_vol({
                "model": "baw", "S_or_F": 100, "K": 100, "T": 1.0,
                "r": 0.05, "market_price": price, "q": 0.02,
                "option_type": "put"
            })
            assert any(issubclass(x.category, DeprecationWarning) for x in w)
        assert result["converged"]

    def test_baw_bounds_check_in_response(self):
        import warnings
        with warnings.catch_warnings(record=True):
            warnings.simplefilter("always")
            result = dispatcher.price({
                "model": "baw", "S": 100, "K": 100,
                "T": 1.0, "r": 0.05, "sigma": 0.20, "q": 0.02
            })
        assert "bounds_check" in result
        assert result["bounds_check"]["valid"] is True

    def test_baw_rejects_missing_sigma(self):
        with pytest.raises(ValueError, match="sigma"):
            dispatcher.price({"model": "baw", "S": 100, "K": 100,
                              "T": 1.0, "r": 0.05})
