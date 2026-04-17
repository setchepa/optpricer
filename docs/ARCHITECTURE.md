# Architecture

How **optpricer** is structured, why, and what the boundaries are.

## Directory layout

```
.
├── engine/                  # Pure pricing library — no HTTP concerns
│   ├── dispatcher.py        # Single public entry: price / greeks / implied_vol
│   ├── iv_solver.py         # Scalar Newton-Raphson + Brent fallback
│   ├── iv_solver_vectorized.py   # NumPy-broadcast Newton for batches
│   ├── bounds.py            # No-arbitrage bounds, parity checks
│   ├── greeks.py            # Shared Greeks utilities
│   ├── parity.py            # Put-call parity diagnostics
│   ├── validation.py        # Input validation (raises ValueError)
│   ├── utils.py
│   ├── models/              # One file per pricing model
│   │   ├── black_scholes.py
│   │   ├── black76.py
│   │   ├── bachelier.py
│   │   ├── crr.py           # Cox-Ross-Rubinstein binomial tree
│   │   └── baw.py           # Deprecated; delegates to CRR
│   └── analytics/           # Surface fitting, strategy P&L, scenario shocks
│
├── api/                     # FastAPI HTTP layer — thin wrapper over engine
│   ├── main.py              # App, CORS, timing middleware, exception handler
│   ├── config.py            # Pydantic Settings (env-file driven)
│   ├── models/              # Pydantic request/response schemas
│   ├── routers/             # Endpoint groups
│   │   ├── pricing.py       # /price /greeks /iv
│   │   ├── batch.py         # /greeks/batch /iv/batch
│   │   ├── analytics.py     # /surface /strategy /scenario
│   │   └── health.py        # /health /info
│   └── middleware/          # (Reserved — tier gating removed in OSS build)
│
├── tests/                   # pytest suite — ~730 tests
├── docs/                    # USAGE.md, ARCHITECTURE.md
├── scripts/                 # Diagnostic / benchmark scripts
├── validation/              # Market-data comparison harness (uses yfinance)
├── Dockerfile
├── pyproject.toml
└── requirements.txt
```

## Design principles

### 1. One dispatcher, no cross-imports

The FastAPI layer never imports a model module. All requests go through
[engine/dispatcher.py](../engine/dispatcher.py), which owns the model
taxonomy and the routing `match` statement. This means:

- Adding a new pricing model is a single-file change in `engine/models/`
  plus a case arm in `dispatcher.py`.
- Swapping implementations (e.g. moving from analytical Black 76 to a
  Fourier-transform variant) doesn't ripple into the API layer.
- Test code can import `engine.dispatcher` without pulling the full
  FastAPI surface.

### 2. Safe pricers wrap raw pricers

Each analytical model exposes two functions:

- `_price(...)` — the raw formula, suitable for batch math where you've
  already filtered inputs.
- `_price_safe(...)` — the production entry point, with explicit guards
  for degenerate regimes (`T → 0`, `σ → 0`, intrinsic-at-expiry) and
  no-arbitrage bounds. Returns a structured dict including a `degenerate`
  flag so callers can distinguish "computed normally" from "returned
  intrinsic because input was at a corner case."

The dispatcher uses the `_price_safe` variants. Performance-sensitive
code paths inside the engine (e.g. the vectorized IV solver) can call
`_price` directly when they've pre-validated inputs.

### 3. Two-stage implied-volatility solver

IV inversion is the engine's hottest code path. The design:

1. **Newton-Raphson** (primary). Fast quadratic convergence near the
   root. Starts from a moneyness-aware initial guess, uses analytical
   vega as the derivative.
2. **Brent** (fallback). Triggered when Newton fails to converge or the
   iterate leaves a sensible bracket. Brent is slower but guaranteed to
   bracket a root when one exists inside the no-arbitrage bounds.

The **vectorized** solver ([engine/iv_solver_vectorized.py](../engine/iv_solver_vectorized.py))
runs Newton-Raphson across a NumPy array of contracts simultaneously,
then per-contract falls back to scalar Brent for any that didn't
converge. This gives ~100× speedup on homogeneous books without
sacrificing the robustness of the scalar path.

Bachelier IV uses only the scalar path (the volatility units and
sensitivity profile differ enough that batching buys less).

### 4. No-arbitrage and parity checks on every response

Every pricing response carries a `bounds_check` object. Every Greeks
response carries `greeks_check`. These run cheap sanity checks (e.g.
`call_price + K*exp(-rT) ≥ put_price + S*exp(-qT)` for parity) and
return structured flags. They do not raise — callers decide what to do.

This makes the API self-diagnosing. A user who passes bad input (negative
strike, expired contract, inconsistent vol) gets the price that was
computable *plus* a human-readable explanation of the violation, instead
of a silent NaN.

### 5. Vol-regime robustness

The suite is validated across 185 underlyings spanning IV regimes from 6%
(T-bill ETFs like BIL, SGOV) to 200%+ (leveraged / crypto ETFs). The
guardrails in `_price_safe` and the bounds checker were tuned against
real-world edge cases rather than theoretical ones. Known biases
documented in `docs/USAGE.md` (dividend handling, vendor-IV divergence
at high vol).

## Request lifecycle (HTTP)

```
Client
  │
  ▼
FastAPI app (api/main.py)
  │  CORS → timing middleware → exception handler
  ▼
Router (api/routers/*)
  │  Pydantic validation (api/models/requests.py)
  │  Param normalization (S→F for Black 76/Bachelier, etc.)
  ▼
engine.dispatcher.price / greeks / implied_vol
  │  engine.validation → model-specific guards
  ▼
engine/models/<model>.py  (pricing formula or tree)
  │
  ▼
engine/bounds.py — parity / no-arb check
  │
  ▼
Pydantic response serialization
  │
  ▼
Client (JSON)
```

## Testing strategy

- **Unit tests per model**: closed-form values against Hull-textbook
  examples and cross-checks between BSM and Black 76 (same inputs, forward
  discounting).
- **Finite-difference Greeks**: every analytical Greek validated against
  a centered-difference bump.
- **Put-call parity**: sampled across a grid of strikes, maturities, vols.
- **IV round-trip**: price → IV → price, with assertions on both
  convergence flag and round-trip error (< 1e-10).
- **Bounds edge cases**: expired options, deep ITM/OTM, extreme vols.
- **FastAPI**: `TestClient`-driven tests for every endpoint, request
  validation, error shape, timing header.

~730 tests run in under 5 seconds on the `_safe` path; the suite doubles
as a regression net when new models are added.

## What's intentionally not here

- **Authentication / rate limiting**: the library is stateless; hosts
  should put this in an upstream reverse proxy or gateway.
- **Market-data integration**: `validation/` uses `yfinance` for
  regression testing, but the engine itself takes raw numeric inputs —
  data ingestion belongs in caller code.
- **Persistence**: no database, no caching layer. Callers that need
  memoization should wrap the dispatcher.
- **Vendor IV parity**: the engine returns raw BS IV from market prices.
  Bloomberg / Yahoo apply undocumented smoothing, especially on
  high-vol products. Expect divergence; it's a feature, not a bug.

## Extending the engine

To add a new pricing model (`foo`):

1. Create `engine/models/foo.py` with at least
   `foo_price(...)`, `foo_price_safe(...)`, and `foo_greeks(...)`.
2. Import into `engine/dispatcher.py` and add `case "foo":` arms to
   `price()` and `greeks()`.
3. Add model-specific validation in `engine/validation.py`.
4. Update `api/models/requests.py` if the input schema differs from BSM.
5. Add tests under `tests/test_foo.py` — aim for parity with the coverage
   style of `tests/test_black_scholes.py`.

No changes to `api/routers/` should be needed unless the new model
introduces a new endpoint shape.
