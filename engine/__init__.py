"""Option Pricing & Analytics Engine.

Provides Black-Scholes-Merton, Black 76, and Bachelier pricing models
with Greeks, implied volatility solving, and put-call parity validation.
"""

from .dispatcher import price, greeks, implied_vol, implied_vol_batch
from .bounds import check_bounds, check_bounds_bachelier, check_greeks_bounds

__all__ = [
    "price", "greeks", "implied_vol", "implied_vol_batch",
    "check_bounds", "check_bounds_bachelier", "check_greeks_bounds",
]
