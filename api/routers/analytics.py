"""Analytics endpoints: /surface, /strategy, /scenario."""

from fastapi import APIRouter, Request, HTTPException
from api.models.requests import SurfaceRequest, StrategyRequest, ScenarioRequest
from api.models.responses import SurfaceResponse, StrategyResponse, ScenarioResponse
import numpy as np

router = APIRouter(tags=["Analytics"])


def _convert_numpy(obj):
    """Recursively convert numpy types to Python native for JSON."""
    if isinstance(obj, dict):
        return {k: _convert_numpy(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_convert_numpy(v) for v in obj]
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    return obj


@router.post("/surface", response_model=SurfaceResponse,
             summary="Volatility surface fitting",
             description="""Fit a volatility surface from market option quotes.

**Interpreting the `skew` field:** Negative skew = puts expensive (equity-like).
Positive skew = calls expensive (supply shock fear). Confirmed patterns:
Equities/ETFs: negative (-20 to -80 pts). Leveraged ETFs: steep negative (-80 to -200).
Crypto (IBIT, GBTC): negative (-60 to -110). FX (FXE, FXY): near-zero to mild negative.
Agriculture (DBA, CORN, WEAT): positive skew (+30 to +60) — supply shock protection.

**Interpreting `fit_error`:** Reported in vol points (absolute). For high-vol products
a 3pt RMSE on 100% IV = 3% relative error (good), vs 3pt on 8% IV = 37% (poor).

**Thin market note:** These tickers structurally return raw interpolation:
XLRE, IONQ, AMC, DRIP, DBB, BIL, EWS, UDN, FXC — insufficient listed strikes.""")
async def vol_surface(body: SurfaceRequest, request: Request):
    from engine.analytics.surface import build_surface, OptionQuote
    import dataclasses
    quotes = [OptionQuote(**q.model_dump()) for q in body.quotes]
    try:
        surface = build_surface(quotes=quotes, S=body.S, r=body.r, q=body.q,
                                model=body.model, iv_model=body.iv_model)
        return dataclasses.asdict(surface)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/strategy", response_model=StrategyResponse,
             summary="Multi-leg strategy analytics")
async def strategy_analytics(body: StrategyRequest, request: Request):
    from engine.analytics.strategy import StrategyLeg, strategy_pnl
    legs = [StrategyLeg(**l.model_dump()) for l in body.legs]
    try:
        return strategy_pnl(legs=legs, S=body.S, r=body.r, q=body.q,
                            model=body.model,
                            spot_range=tuple(body.spot_range) if body.spot_range else None)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/scenario", response_model=ScenarioResponse,
             summary="Scenario shock analysis")
async def scenario_analysis(body: ScenarioRequest, request: Request):
    from engine.analytics.scenario import run_scenario, Shock
    import dataclasses
    shocks = [Shock(**s.model_dump()) for s in body.shocks]
    try:
        results = run_scenario(S=body.S, K=body.K, T=body.T, r=body.r,
                               sigma=body.sigma, q=body.q,
                               option_type=body.option_type, model=body.model,
                               shocks=shocks)
        return _convert_numpy(
            {"results": [dataclasses.asdict(r) for r in results]})
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
