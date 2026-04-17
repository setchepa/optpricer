"""Parameter validation for the options pricing engine dispatcher.

Ensures required parameters are present, rejects common mistakes
(e.g. passing S to a futures model), and fills in defaults.
"""

REQUIRED_PARAMS = {
    "bs": {
        "price": {
            "required": ["S", "K", "T", "r", "sigma"],
            "optional": {"q": 0.0, "option_type": "call"},
        },
        "greeks": {
            "required": ["S", "K", "T", "r", "sigma"],
            "optional": {"q": 0.0, "option_type": "call",
                         "second_order": False},
        },
        "implied_vol": {
            "required": ["S_or_F", "K", "T", "r", "market_price"],
            "optional": {"q": 0.0, "option_type": "call"},
        },
    },
    "black76": {
        "price": {
            "required": ["F", "K", "T", "r", "sigma"],
            "optional": {"option_type": "call"},
        },
        "greeks": {
            "required": ["F", "K", "T", "r", "sigma"],
            "optional": {"option_type": "call", "second_order": False},
        },
        "implied_vol": {
            "required": ["S_or_F", "K", "T", "r", "market_price"],
            "optional": {"option_type": "call"},
        },
    },
    "crr": {
        "price": {
            "required": ["S", "K", "T", "r", "sigma"],
            "optional": {"q": 0.0, "option_type": "call", "N": 150},
        },
        "greeks": {
            "required": ["S", "K", "T", "r", "sigma"],
            "optional": {"q": 0.0, "option_type": "call", "N": 150},
        },
        "implied_vol": {
            "required": ["S_or_F", "K", "T", "r", "market_price"],
            "optional": {"q": 0.0, "option_type": "call", "N": 150},
        },
    },
    "baw": {
        "price": {
            "required": ["S", "K", "T", "r", "sigma"],
            "optional": {"q": 0.0, "option_type": "call"},
        },
        "greeks": {
            "required": ["S", "K", "T", "r", "sigma"],
            "optional": {"q": 0.0, "option_type": "call"},
        },
        "implied_vol": {
            "required": ["S_or_F", "K", "T", "r", "market_price"],
            "optional": {"q": 0.0, "option_type": "call"},
        },
    },
    "bachelier": {
        "price": {
            "required": ["F", "K", "T", "r", "sigma_n"],
            "optional": {"option_type": "call"},
        },
        "greeks": {
            "required": ["F", "K", "T", "r", "sigma_n"],
            "optional": {"option_type": "call"},
        },
        "implied_vol": {
            "required": ["S_or_F", "K", "T", "r", "market_price"],
            "optional": {"option_type": "call"},
        },
    },
}


def validate_params(params: dict, model: str, operation: str) -> dict:
    """Validate and normalize parameters for a pricing operation.

    Args:
        params: Raw parameter dict from the caller.
        model: Model name ("bs", "black76", "bachelier").
        operation: Operation name ("price", "greeks", "implied_vol").

    Returns:
        Clean dict with defaults filled in and model key set.

    Raises:
        ValueError: If model/operation unknown, required params missing,
            or S passed instead of F for futures models.
    """
    spec = REQUIRED_PARAMS.get(model)
    if spec is None:
        raise ValueError(
            f"Unknown model '{model}'. "
            f"Valid models: {list(REQUIRED_PARAMS)}"
        )

    op_spec = spec.get(operation)
    if op_spec is None:
        raise ValueError(
            f"Unknown operation '{operation}' for model '{model}'. "
            f"Valid operations: {list(spec)}"
        )

    # Detect S vs F confusion for futures models
    if model in ("black76", "bachelier"):
        if "S" in params and "F" not in params:
            raise ValueError(
                f"Black 76 and Bachelier use forward price 'F', "
                f"not spot price 'S'. "
                f"Pass F={params['S']} instead of S={params['S']}."
            )

    # Check required params
    missing = [k for k in op_spec["required"] if k not in params]
    if missing:
        raise ValueError(
            f"Missing required parameters for {model}/{operation}: "
            f"{missing}"
        )

    # Fill defaults, then overlay caller values
    result = dict(op_spec["optional"])
    result.update(params)
    result["model"] = model

    # Validate option_type
    if result.get("option_type") not in ("call", "put"):
        raise ValueError(
            f"option_type must be 'call' or 'put', "
            f"got '{result.get('option_type')}'"
        )

    return result
