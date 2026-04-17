"""Unified Greeks dispatcher.

Provides a single interface for computing Greeks across all models.
Delegates to model-specific implementations.
"""

from .models.black_scholes import bs_greeks
from .models.black76 import b76_greeks
from .models.bachelier import bachelier_greeks


def compute_greeks(model: str, **kwargs) -> dict:
    """Compute Greeks using the specified model.

    Args:
        model: "bs", "black76", or "bachelier".
        **kwargs: Model-specific parameters.

    Returns:
        Dict with price and all computed Greeks.
    """
    match model:
        case "bs":
            return bs_greeks(**kwargs)
        case "black76":
            return b76_greeks(**kwargs)
        case "bachelier":
            return bachelier_greeks(**kwargs)
        case _:
            raise ValueError(
                f"Unknown model '{model}'. Use 'bs', 'black76', or 'bachelier'."
            )
