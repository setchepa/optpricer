"""Pydantic response models for the API."""

from pydantic import BaseModel
from typing import Optional


class PriceResponse(BaseModel):
    price: float
    intrinsic: float
    time_value: float
    model: str
    early_exercise_premium: Optional[float] = None
    degenerate: bool = False
    bounds_check: dict


class GreeksResponse(BaseModel):
    price: float
    delta: float
    gamma: float
    theta: float
    vega: float
    rho: Optional[float] = None
    vanna: Optional[float] = None
    volga: Optional[float] = None
    charm: Optional[float] = None
    model: str
    degenerate: bool = False
    greeks_check: dict


class IVResponse(BaseModel):
    iv: Optional[float]
    converged: bool
    method: Optional[str]
    iterations: Optional[int] = None
    error: Optional[str]
    moneyness: Optional[float] = None
    model: str = "bs"
    european_iv: Optional[float] = None
    early_exercise_premium: Optional[float] = None


class BatchGreeksItem(BaseModel):
    index: int
    price: Optional[float] = None
    delta: Optional[float] = None
    gamma: Optional[float] = None
    theta: Optional[float] = None
    vega: Optional[float] = None
    rho: Optional[float] = None
    error: Optional[str] = None


class GreeksBatchResponse(BaseModel):
    model: str
    count: int
    results: list[BatchGreeksItem]


class IVBatchItem(BaseModel):
    index: int
    iv: Optional[float] = None
    converged: bool
    method: Optional[str] = None
    error: Optional[str] = None


class IVBatchResponse(BaseModel):
    model: str
    count: int
    converged_count: int
    results: list[IVBatchItem]


class SurfaceSliceResponse(BaseModel):
    T: float
    strikes: list[float]
    ivs: list[float]
    atm_iv: float
    skew: float
    smile_curvature: float
    fit_error: float
    svi_params: Optional[dict] = None
    butterfly_arb: bool
    min_density: float = 0.0
    svi_skipped_reason: Optional[str] = None


class SurfaceResponse(BaseModel):
    S: float
    r: float
    q: float
    slices: list[SurfaceSliceResponse]
    term_structure: list[dict]
    calendar_arb: bool
    any_butterfly_arb: bool
    model: str
    extraction_failures: list[str]
    low_T_warnings: list[str]


class StrategyResponse(BaseModel):
    net_premium: float
    breakevens: list[float]
    max_profit: Optional[float] = None
    max_loss: Optional[float] = None
    max_profit_bounded: bool
    max_loss_bounded: bool
    net_delta: float
    net_gamma: float
    net_theta: float
    net_vega: float
    pnl_grid: list[dict]
    legs: list[dict]


class ScenarioResultItem(BaseModel):
    label: str
    S_shocked: float
    sigma_shocked: float
    T_shocked: float
    r_shocked: float
    price_base: float
    price_shocked: float
    pnl: float
    pnl_pct: Optional[float] = None
    delta_base: float
    delta_shocked: float
    pnl_attribution: dict


class ScenarioResponse(BaseModel):
    results: list[ScenarioResultItem]


class ErrorResponse(BaseModel):
    error: str
    detail: Optional[str] = None
    code: str
