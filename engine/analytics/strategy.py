"""Multi-leg option strategy analytics: P&L profiles, breakevens, net Greeks."""

import numpy as np
from dataclasses import dataclass

from engine.models.black_scholes import bs_price, bs_greeks
from engine.models.black76 import b76_price, b76_greeks
from engine.models.bachelier import bachelier_price, bachelier_greeks
from engine.models.crr import crr_price, crr_greeks
from engine.analytics import CRR_BATCH_N


@dataclass
class StrategyLeg:
    """One leg of a multi-leg strategy."""
    K: float
    T: float
    option_type: str
    position: float
    sigma: float
    contracts: float = 1.0
    premium_paid: float | None = None


NAMED_STRATEGIES = {
    "long_call": [{"position": +1, "option_type": "call"}],
    "long_put": [{"position": +1, "option_type": "put"}],
    "short_call": [{"position": -1, "option_type": "call"}],
    "short_put": [{"position": -1, "option_type": "put"}],
    "straddle": [{"position": +1, "option_type": "call"},
                 {"position": +1, "option_type": "put"}],
    "strangle": [{"position": +1, "option_type": "call", "K_offset": +5},
                 {"position": +1, "option_type": "put", "K_offset": -5}],
    "bull_call_spread": [{"position": +1, "option_type": "call", "K_offset": 0},
                         {"position": -1, "option_type": "call", "K_offset": +5}],
    "bear_put_spread": [{"position": +1, "option_type": "put", "K_offset": 0},
                        {"position": -1, "option_type": "put", "K_offset": -5}],
    "iron_condor": [{"position": -1, "option_type": "put", "K_offset": -10},
                    {"position": +1, "option_type": "put", "K_offset": -5},
                    {"position": +1, "option_type": "call", "K_offset": +5},
                    {"position": -1, "option_type": "call", "K_offset": +10}],
    "butterfly": [{"position": +1, "option_type": "call", "K_offset": -5},
                  {"position": -2, "option_type": "call", "K_offset": 0},
                  {"position": +1, "option_type": "call", "K_offset": +5}],
    "risk_reversal": [{"position": -1, "option_type": "put", "K_offset": -5},
                      {"position": +1, "option_type": "call", "K_offset": +5}],
    "calendar_spread": [{"position": -1, "option_type": "call", "T_offset": 0},
                        {"position": +1, "option_type": "call", "T_offset": 0.25}],
}


def _price_one(S, K, T, r, sigma, q, option_type, model):
    """Price a single option using the specified model."""
    if model == "crr":
        return crr_price(S=S, K=K, T=T, r=r, sigma=sigma,
                         q=q, option_type=option_type, N=CRR_BATCH_N)
    return bs_price(S=S, K=K, T=T, r=r, sigma=sigma,
                    q=q, option_type=option_type)


def _greeks_one(S, K, T, r, sigma, q, option_type, model):
    """Get Greeks for a single option."""
    if model == "crr":
        return crr_greeks(S=S, K=K, T=T, r=r, sigma=sigma,
                          q=q, option_type=option_type, N=CRR_BATCH_N)
    return bs_greeks(S=S, K=K, T=T, r=r, sigma=sigma,
                     q=q, option_type=option_type)


def price_legs(
    legs: list[StrategyLeg],
    S: float,
    r: float,
    q: float = 0.0,
    model: str = "bs",
) -> list[dict]:
    """Price each leg independently.

    Returns list of dicts with leg details and premiums.
    """
    results = []
    for i, leg in enumerate(legs):
        unit_price = _price_one(S, leg.K, leg.T, r, leg.sigma, q,
                                leg.option_type, model)
        if leg.premium_paid is not None:
            leg_premium = leg.premium_paid
        else:
            leg_premium = leg.position * leg.contracts * unit_price

        results.append({
            "leg_index": i,
            "K": leg.K,
            "T": leg.T,
            "option_type": leg.option_type,
            "position": leg.position,
            "sigma": leg.sigma,
            "contracts": leg.contracts,
            "unit_price": round(unit_price, 8),
            "leg_premium": round(leg_premium, 8),
        })
    return results


def strategy_pnl(
    legs: list[StrategyLeg],
    S: float,
    r: float,
    q: float = 0.0,
    model: str = "bs",
    spot_range: tuple[float, float, int] | None = None,
) -> dict:
    """Compute full P&L profile and risk metrics for a strategy.

    Returns dict with net_premium, breakevens, max_profit, max_loss,
    pnl_grid, and net Greeks.
    """
    priced = price_legs(legs, S, r, q, model)
    net_premium = sum(p["leg_premium"] for p in priced)

    # P&L grid
    if spot_range is None:
        s_min, s_max, n_steps = S * 0.70, S * 1.30, 61
    else:
        s_min, s_max, n_steps = spot_range

    S_grid = np.linspace(s_min, s_max, n_steps)
    pnl_grid = []

    for S_i in S_grid:
        payoff = 0.0
        for leg in legs:
            if leg.option_type == "call":
                payoff += leg.position * leg.contracts * max(0, S_i - leg.K)
            else:
                payoff += leg.position * leg.contracts * max(0, leg.K - S_i)
        pnl = payoff - net_premium
        pnl_grid.append({"S": round(float(S_i), 4), "pnl": round(pnl, 8)})

    pnls = [p["pnl"] for p in pnl_grid]

    # Breakevens
    breakevens = []
    for i in range(len(pnls) - 1):
        if pnls[i] * pnls[i + 1] < 0:
            # Linear interpolation
            S1, S2 = S_grid[i], S_grid[i + 1]
            p1, p2 = pnls[i], pnls[i + 1]
            be = S1 - p1 * (S2 - S1) / (p2 - p1)
            breakevens.append(round(float(be), 4))

    # Max profit/loss with analytical bounds detection
    max_pnl_val = max(pnls)
    min_pnl_val = min(pnls)
    max_pnl_idx = pnls.index(max_pnl_val)
    min_pnl_idx = pnls.index(min_pnl_val)

    bounds = _analyze_bounds(legs)
    max_profit = round(max_pnl_val, 8) if bounds["profit_bounded"] else None
    max_loss = round(min_pnl_val, 8) if bounds["loss_bounded"] else None

    spot_max_profit = round(float(S_grid[max_pnl_idx]), 4) if max_profit is not None else None
    spot_max_loss = round(float(S_grid[min_pnl_idx]), 4) if max_loss is not None else None

    # Net Greeks
    net_delta = 0.0
    net_gamma = 0.0
    net_theta = 0.0
    net_vega = 0.0

    for leg in legs:
        g = _greeks_one(S, leg.K, leg.T, r, leg.sigma, q,
                        leg.option_type, model)
        net_delta += leg.position * leg.contracts * g["delta"]
        net_gamma += leg.position * leg.contracts * g["gamma"]
        net_theta += leg.position * leg.contracts * g["theta"]
        net_vega += leg.position * leg.contracts * g["vega"]

    return {
        "net_premium": round(net_premium, 8),
        "legs": priced,
        "breakevens": sorted(breakevens),
        "max_profit": max_profit,
        "max_loss": max_loss,
        "max_profit_bounded": bounds["profit_bounded"],
        "max_loss_bounded": bounds["loss_bounded"],
        "pnl_grid": pnl_grid,
        "net_delta": round(net_delta, 8),
        "net_gamma": round(net_gamma, 8),
        "net_theta": round(net_theta, 8),
        "net_vega": round(net_vega, 8),
        "spot_at_max_profit": spot_max_profit,
        "spot_at_max_loss": spot_max_loss,
    }


def _analyze_bounds(legs: list[StrategyLeg]) -> dict:
    """Determine analytically whether strategy P&L is bounded.

    Returns dict with profit_bounded and loss_bounded booleans.
    """
    net_long_calls = sum(l.position * l.contracts
                         for l in legs if l.option_type == "call"
                         and l.position > 0)
    net_short_calls = sum(abs(l.position) * l.contracts
                          for l in legs if l.option_type == "call"
                          and l.position < 0)
    net_long_puts = sum(l.position * l.contracts
                        for l in legs if l.option_type == "put"
                        and l.position > 0)
    net_short_puts = sum(abs(l.position) * l.contracts
                         for l in legs if l.option_type == "put"
                         and l.position < 0)

    # Uncovered long calls → unbounded profit (S → ∞)
    uncovered_long_call = max(0, net_long_calls - net_short_calls)
    # Uncovered short calls → unbounded loss (S → ∞)
    uncovered_short_call = max(0, net_short_calls - net_long_calls)

    profit_bounded = (uncovered_long_call < 1e-8)
    loss_bounded = (uncovered_short_call < 1e-8)

    return {
        "profit_bounded": profit_bounded,
        "loss_bounded": loss_bounded,
    }


def build_named_strategy(
    name: str,
    S: float,
    K: float,
    T: float,
    sigma: float,
    r: float,
    q: float = 0.0,
    model: str = "bs",
) -> dict:
    """Build a named strategy and compute full P&L analytics.

    K_offset and T_offset from NAMED_STRATEGIES are applied to K and T.
    """
    if name not in NAMED_STRATEGIES:
        raise ValueError(f"Unknown strategy '{name}'. "
                         f"Valid: {list(NAMED_STRATEGIES)}")

    template = NAMED_STRATEGIES[name]
    legs = []
    for spec in template:
        actual_K = K + spec.get("K_offset", 0)
        actual_T = T + spec.get("T_offset", 0)
        position = spec["position"]
        legs.append(StrategyLeg(
            K=actual_K, T=actual_T,
            option_type=spec["option_type"],
            position=position, sigma=sigma,
            contracts=abs(position),
        ))
        # Fix: position should be sign only, contracts = abs
        legs[-1].position = 1.0 if position > 0 else -1.0
        legs[-1].contracts = abs(position)

    result = strategy_pnl(legs=legs, S=S, r=r, q=q, model=model)
    result["strategy_name"] = name
    return result
