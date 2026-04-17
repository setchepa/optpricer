"""Fetch options chain and market data from Yahoo Finance."""

import yfinance as yf
import pandas as pd
import numpy as np
from datetime import datetime, date
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class MarketSnapshot:
    """All data needed to price and validate one options chain."""
    ticker: str
    fetch_time: datetime
    spot: float
    spot_bid: float
    spot_ask: float
    risk_free_rate: float
    dividend_yield: float
    chain: pd.DataFrame
    expiries_used: list[str]


def fetch_risk_free_rate() -> float:
    """Fetch 3-month T-bill yield from Yahoo Finance (^IRX).

    Converts from annualized percent to continuously compounded decimal.
    Returns 0.05 as fallback if fetch fails.
    """
    try:
        tbill = yf.Ticker("^IRX")
        hist = tbill.history(period="1d")
        if hist.empty:
            return 0.05
        yield_pct = hist["Close"].iloc[-1]
        return float(np.log(1 + yield_pct / 100))
    except Exception:
        return 0.05


def fetch_options_chain(ticker: str = "SPY",
                        max_expiries: int = 4) -> MarketSnapshot:
    """Fetch full options chain for a ticker across multiple expiries.

    Args:
        ticker: Stock/ETF ticker symbol.
        max_expiries: Maximum number of expiration dates to fetch.

    Returns:
        MarketSnapshot with unified chain DataFrame.
    """
    t = yf.Ticker(ticker)

    # Spot price
    info = t.fast_info
    spot = float(info.last_price)
    try:
        spot_bid = float(info.bid) if hasattr(info, "bid") else spot * 0.9999
        spot_ask = float(info.ask) if hasattr(info, "ask") else spot * 1.0001
    except Exception:
        spot_bid = spot_ask = spot

    # Dividend yield — prefer trailingAnnualDividendYield (more reliable)
    try:
        info_dict = t.info
        div_yield = float(
            info_dict.get("trailingAnnualDividendYield", 0.0) or 0.0
        )
        # Sanity cap: SPY yields ~1.3%, no equity ETF yields > 15%
        if div_yield > 0.15:
            div_yield = 0.0
        div_yield = np.log(1 + div_yield) if div_yield > 0 else 0.0
    except Exception:
        div_yield = 0.0

    r = fetch_risk_free_rate()

    # Expiry selection: 7 days to 18 months out
    all_expiries = t.options
    today = date.today()
    valid = []
    for exp in all_expiries:
        exp_date = datetime.strptime(exp, "%Y-%m-%d").date()
        days_out = (exp_date - today).days
        if 7 <= days_out <= 548:
            valid.append((exp, days_out))

    if len(valid) <= max_expiries:
        selected = [e for e, _ in valid]
    else:
        step = len(valid) / max_expiries
        selected = [valid[int(i * step)][0] for i in range(max_expiries)]

    fetch_time = datetime.now()
    all_rows = []

    for expiry in selected:
        exp_date = datetime.strptime(expiry, "%Y-%m-%d").date()
        T = max((exp_date - today).days / 365.0, 1e-6)

        chain_obj = t.option_chain(expiry)

        for option_type, df in [("call", chain_obj.calls),
                                ("put", chain_obj.puts)]:
            df = df.copy()
            df["expiry"] = expiry
            df["option_type"] = option_type
            df["T"] = T
            df["S"] = spot
            df["r"] = r
            df["q"] = div_yield
            df["mid"] = (df["bid"] + df["ask"]) / 2
            df["implied_vol_yf"] = df.get("impliedVolatility", np.nan)

            df = df.rename(columns={
                "strike": "strike",
                "bid": "bid",
                "ask": "ask",
                "lastPrice": "last",
                "volume": "volume",
                "openInterest": "open_interest",
            })

            cols = ["expiry", "option_type", "strike", "bid", "ask", "mid",
                    "last", "volume", "open_interest", "implied_vol_yf",
                    "T", "S", "r", "q"]
            existing = [c for c in cols if c in df.columns]
            df = df[existing]

            # Basic filters
            df = df[df["strike"] > 0]
            df = df[~((df["bid"] == 0) & (df["ask"] == 0))]
            df = df[df["mid"] >= 0]

            all_rows.append(df)

    chain = pd.concat(all_rows, ignore_index=True)

    return MarketSnapshot(
        ticker=ticker,
        fetch_time=fetch_time,
        spot=spot,
        spot_bid=spot_bid,
        spot_ask=spot_ask,
        risk_free_rate=r,
        dividend_yield=div_yield,
        chain=chain,
        expiries_used=selected,
    )
