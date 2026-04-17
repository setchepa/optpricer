# Usage guide

This guide covers both ways to use **optpricer**:

1. As a Python library (call pricing functions directly)
2. As an HTTP service (run the FastAPI server and make requests)

---

## 1. Library usage

Everything flows through a single entry module: `engine.dispatcher`.

```python
from engine.dispatcher import price, greeks, implied_vol, implied_vol_batch
```

### Pricing a European option (Black-Scholes-Merton)

```python
result = price({
    "model": "bs",
    "S": 100,            # spot
    "K": 100,            # strike
    "T": 1.0,            # years to expiry
    "r": 0.05,           # risk-free rate
    "sigma": 0.20,       # volatility (decimal)
    "q": 0.0,            # dividend yield (optional, default 0)
    "option_type": "call",
})
# result -> {"price": 10.45, "intrinsic": 0.0, "time_value": 10.45,
#            "model": "black_scholes_merton", "degenerate": False,
#            "bounds_check": {...}}
```

### Futures option (Black 76) — use `F` instead of `S`

```python
result = price({
    "model": "black76",
    "S": 100,            # the field is named `S` in the dispatcher input;
                         # the dispatcher maps it to F internally
    "K": 100, "T": 1.0, "r": 0.05, "sigma": 0.25,
    "option_type": "call",
})
```

When calling the low-level `engine/models/black76.py` directly, use `F` as the
argument name. The dispatcher normalizes `S` → `F` for Black 76 and Bachelier.

### Interest-rate / negative-rate option (Bachelier)

```python
result = price({
    "model": "bachelier",
    "S": 100, "K": 100, "T": 1.0, "r": 0.0,
    "sigma": 20.0,       # Bachelier σ is a price-unit (absolute) vol
    "option_type": "call",
})
```

### American option (CRR binomial tree)

```python
result = price({
    "model": "crr",
    "S": 100, "K": 100, "T": 1.0, "r": 0.05,
    "sigma": 0.20, "q": 0.02,
    "option_type": "put",
    "N": 150,            # tree steps (optional; default 150, max 150 in API)
})
```

### Greeks — first and second order

```python
g = greeks({
    "model": "bs",
    "S": 100, "K": 100, "T": 1.0,
    "r": 0.05, "sigma": 0.20, "q": 0.0,
    "option_type": "call",
    "second_order": True,
})
# g contains: price, delta, gamma, theta, vega, rho,
#             vanna, volga, charm (when second_order=True, BS/B76 only),
#             greeks_check (numerical sanity flags)
```

### Implied volatility

```python
iv = implied_vol({
    "model": "bs",
    "S_or_F": 100, "K": 100, "T": 1.0, "r": 0.05, "q": 0.0,
    "market_price": 10.45,
    "option_type": "call",
})
# iv -> {"iv": 0.2001, "converged": True, "method": "newton-raphson",
#        "iterations": 4, "moneyness": "atm", ...}
```

The solver is two-stage: vectorizable Newton-Raphson first, then a Brent
fallback if convergence fails or the market price is near a bound.

### Batch implied volatility

For large books, use the batch solver — for homogeneous BSM / Black 76
batches it's vectorized with NumPy broadcasting.

```python
contracts = [
    {"model": "bs", "S_or_F": 100, "K": K, "T": 1.0, "r": 0.05, "q": 0.0,
     "market_price": mp, "option_type": "call"}
    for K, mp in strikes_and_prices
]
results = implied_vol_batch(contracts)
```

---

## 2. HTTP server

Start the API:

```bash
uvicorn api.main:app --reload
```

Open [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs) for an
interactive OpenAPI UI, or `/redoc` for a reference-style view.

Or run the container:

```bash
docker build -t optpricer .
docker run -p 8000:8000 optpricer
```

### Endpoint reference

| Method | Path | Request body | Returns |
| --- | --- | --- | --- |
| POST | `/price` | `PriceRequest` | `{price, intrinsic, time_value, model, degenerate, bounds_check}` |
| POST | `/greeks` | `GreeksRequest` | First- + (optionally) second-order Greeks |
| POST | `/iv` | `IVRequest` | `{iv, converged, method, iterations, ...}` |
| POST | `/greeks/batch` | `GreeksBatchRequest` | `{model, count, results: [...]}` |
| POST | `/iv/batch` | `IVBatchRequest` | `{model, count, converged_count, results: [...]}` |
| POST | `/surface` | `SurfaceRequest` | Volatility-surface fit parameters |
| POST | `/strategy` | `StrategyRequest` | Multi-leg strategy P&L analytics |
| POST | `/scenario` | `ScenarioRequest` | Option values under a list of shocks |
| GET | `/health` | — | `{"status": "ok"}` |
| GET | `/info` | — | Server / model metadata |

### Example requests

**Single BSM call:**

```bash
curl -s http://127.0.0.1:8000/price \
  -H 'Content-Type: application/json' \
  -d '{"model":"bs","S":100,"K":100,"T":1.0,"r":0.05,"sigma":0.2,"option_type":"call"}'
```

**Greeks with second-order terms:**

```bash
curl -s http://127.0.0.1:8000/greeks \
  -H 'Content-Type: application/json' \
  -d '{"model":"bs","S":100,"K":105,"T":0.5,"r":0.05,"sigma":0.3,"q":0.0,
       "option_type":"call","second_order":true}'
```

**Implied volatility:**

```bash
curl -s http://127.0.0.1:8000/iv \
  -H 'Content-Type: application/json' \
  -d '{"model":"bs","S":100,"K":100,"T":1.0,"r":0.05,"q":0.0,
       "market_price":10.45,"option_type":"call"}'
```

**Batch Greeks:**

```bash
curl -s http://127.0.0.1:8000/greeks/batch \
  -H 'Content-Type: application/json' \
  -d '{"model":"bs","contracts":[
        {"S":100,"K":95,"T":1.0,"r":0.05,"sigma":0.2,"q":0.0,"option_type":"call"},
        {"S":100,"K":100,"T":1.0,"r":0.05,"sigma":0.2,"q":0.0,"option_type":"call"},
        {"S":100,"K":105,"T":1.0,"r":0.05,"sigma":0.2,"q":0.0,"option_type":"call"}
      ]}'
```

---

## 3. Notes on dividends, vol regimes, and precision

- **Dividends**: All BSM endpoints use a *continuous* yield `q`. For
  high-yield equities (telecom / utilities / REITs with 3–6% annual yield),
  IV and delta may differ from vendor quotes by 1–3 vol points because the
  model cannot represent discrete ex-dividend drops. Pass an
  ex-dividend-adjusted spot for precision hedging on options crossing an
  upcoming ex-div date:
  `S_adj = S - dividend_amount * exp(-r * days_to_exdiv / 365)`.

- **High-vol underlyings**: Pass `sigma` in decimal form regardless of
  regime — `sigma=1.50` for 150% IV works without special handling.

- **Bachelier σ**: Normal-model volatility is expressed in *price units*
  (absolute), not percent — do not convert from lognormal vol.

- **American options**: CRR tree N defaults to 150 steps; this is the
  stability sweet-spot. The API caps N at 150 to prevent O(N²) pathological
  requests.

- **Put-call parity check**: Every pricing response includes a
  `bounds_check` object that flags parity or no-arb violations — useful
  for diagnosing bad input.
