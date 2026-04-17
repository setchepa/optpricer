"""Pydantic request models for the API."""

from pydantic import BaseModel, Field, field_validator
from typing import Literal, Optional
import math

ModelType = Literal["bs", "black76", "bachelier", "crr", "baw"]
OptionType = Literal["call", "put"]


class PriceRequest(BaseModel):
    model: ModelType = Field("bs")
    S: float = Field(..., gt=0)
    K: float = Field(..., gt=0)
    T: float = Field(..., ge=0)
    r: float = Field(...)
    sigma: float = Field(..., gt=0)
    q: float = Field(0.0)
    option_type: OptionType = Field("call")

    @field_validator("S", "K", "sigma", "r", "q", "T", mode="before")
    @classmethod
    def must_be_finite(cls, v):
        if not math.isfinite(float(v)):
            raise ValueError(f"Must be finite, got {v}")
        return v

    @field_validator("sigma")
    @classmethod
    def sigma_sanity(cls, v):
        if v > 20.0:
            raise ValueError("sigma > 20 is likely a units error")
        return v


class GreeksRequest(PriceRequest):
    second_order: bool = Field(False)
    N: int = Field(150, ge=10, le=1000)


class IVRequest(BaseModel):
    model: ModelType = Field("bs")
    S: float = Field(..., gt=0)
    K: float = Field(..., gt=0)
    T: float = Field(..., gt=0)
    r: float = Field(...)
    q: float = Field(0.0)
    market_price: float = Field(..., gt=0)
    option_type: OptionType = Field("call")
    N: int = Field(150, ge=10, le=1000)

    @field_validator("S", "K", "T", "r", "q", "market_price", mode="before")
    @classmethod
    def must_be_finite(cls, v):
        if not math.isfinite(float(v)):
            raise ValueError(f"Must be finite, got {v}")
        return v


class BatchContractItem(BaseModel):
    S: float = Field(..., gt=0)
    K: float = Field(..., gt=0)
    T: float = Field(..., ge=0)
    r: float
    sigma: float = Field(..., gt=0, lt=20.0)
    q: float = Field(0.0)
    option_type: OptionType = Field("call")


class GreeksBatchRequest(BaseModel):
    model: ModelType = Field("bs")
    contracts: list[BatchContractItem] = Field(..., min_length=1, max_length=500)
    second_order: bool = Field(False)
    N: int = Field(50, ge=10, le=200)


class IVBatchContractItem(BaseModel):
    S: float = Field(..., gt=0)
    K: float = Field(..., gt=0)
    T: float = Field(..., gt=0)
    r: float
    q: float = Field(0.0)
    market_price: float = Field(..., gt=0)
    option_type: OptionType = Field("call")


class IVBatchRequest(BaseModel):
    model: ModelType = Field("bs")
    contracts: list[IVBatchContractItem] = Field(..., min_length=1, max_length=500)
    N: int = Field(50, ge=10, le=200)


class OptionQuoteItem(BaseModel):
    K: float = Field(..., gt=0)
    T: float = Field(..., gt=0)
    market_price: float = Field(..., gt=0)
    option_type: OptionType = Field("call")
    weight: float = Field(1.0, gt=0)


class SurfaceRequest(BaseModel):
    S: float = Field(..., gt=0)
    r: float
    q: float = Field(0.0)
    quotes: list[OptionQuoteItem] = Field(..., min_length=3, max_length=1000)
    model: Literal["svi", "raw"] = Field("svi")
    iv_model: Literal["bs", "crr"] = Field("bs")


class StrategyLegItem(BaseModel):
    K: float = Field(..., gt=0)
    T: float = Field(..., gt=0)
    option_type: OptionType = Field("call")
    position: float = Field(...)
    sigma: float = Field(..., gt=0, lt=20.0)
    contracts: float = Field(1.0, gt=0)


class StrategyRequest(BaseModel):
    S: float = Field(..., gt=0)
    r: float
    q: float = Field(0.0)
    model: ModelType = Field("bs")
    legs: list[StrategyLegItem] = Field(..., min_length=1, max_length=20)
    spot_range: Optional[tuple[float, float, int]] = None


class ShockItem(BaseModel):
    dS: Optional[float] = None
    dS_pct: Optional[float] = None
    dsigma: Optional[float] = None
    dsigma_pct: Optional[float] = None
    dT: Optional[float] = None
    dr: Optional[float] = None
    label: str = ""


class ScenarioRequest(BaseModel):
    S: float = Field(..., gt=0)
    K: float = Field(..., gt=0)
    T: float = Field(..., gt=0)
    r: float
    sigma: float = Field(..., gt=0, lt=20.0)
    q: float = Field(0.0)
    option_type: OptionType = Field("call")
    model: ModelType = Field("bs")
    shocks: list[ShockItem] = Field(..., min_length=1, max_length=50)
