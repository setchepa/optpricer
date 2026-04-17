"""Volatility surface analytics: IV extraction, SVI fitting, interpolation."""

import numpy as np
from dataclasses import dataclass, field
from datetime import datetime
from scipy.optimize import minimize

from engine.iv_solver import solve_iv
from engine.analytics import CRR_BATCH_N

SVI_MIN_T = 0.05  # Minimum T for SVI fitting (~18 days)


@dataclass
class OptionQuote:
    """A single market option quote for surface fitting."""
    K: float
    T: float
    market_price: float
    option_type: str
    weight: float = 1.0


@dataclass
class SurfaceSlice:
    """Fitted volatility smile for a single expiry T."""
    T: float
    strikes: list[float]
    ivs: list[float]
    atm_iv: float
    skew: float
    smile_curvature: float
    fit_error: float
    svi_params: dict | None
    butterfly_arb: bool = False
    min_density: float = 0.0
    svi_skipped_reason: str | None = None


@dataclass
class VolSurface:
    """Full fitted volatility surface across all expiries."""
    S: float
    r: float
    q: float
    fit_time: str
    slices: list[SurfaceSlice]
    term_structure: list[dict]
    calendar_arb: bool
    model: str
    extraction_failures: list[str] = field(default_factory=list)
    any_butterfly_arb: bool = False
    low_T_warnings: list[str] = field(default_factory=list)


def extract_iv_surface(
    quotes: list[OptionQuote],
    S: float,
    r: float,
    q: float = 0.0,
    model: str = "bs",
) -> tuple[list[dict], list[str]]:
    """Convert market prices to implied volatilities.

    Returns (extracted, failures) where extracted is a list of dicts
    with IV results and failures is a list of error strings.
    """
    extracted = []
    failures = []
    n_steps = CRR_BATCH_N if model == "crr" else None

    for quote in quotes:
        kwargs = {
            "S_or_F": S, "K": quote.K, "T": quote.T, "r": r,
            "market_price": quote.market_price, "q": q,
            "option_type": quote.option_type, "model": model,
        }
        result = solve_iv(**kwargs)

        if not result["converged"]:
            failures.append(
                f"K={quote.K} T={quote.T:.3f} type={quote.option_type}: "
                f"{result.get('error', 'unknown')}")
            continue

        iv = result["iv"]
        moneyness = quote.K / S

        # Filter outliers
        if iv < 0.001 or iv > 5.0:
            failures.append(
                f"K={quote.K} T={quote.T:.3f}: IV={iv:.4f} out of range")
            continue
        if moneyness < 0.5 or moneyness > 2.0:
            continue

        extracted.append({
            "K": quote.K,
            "T": quote.T,
            "option_type": quote.option_type,
            "market_price": quote.market_price,
            "iv": iv,
            "moneyness": moneyness,
            "weight": quote.weight,
        })

    return extracted, failures


def fit_svi_slice(
    strikes: list[float],
    ivs: list[float],
    F: float,
    T: float,
    weights: list[float] | None = None,
) -> dict:
    """Fit SVI parameterization to a single expiry slice.

    SVI total variance: w(k) = a + b*(rho*(k-m) + sqrt((k-m)^2 + sigma^2))
    where k = log(K/F).

    Returns dict with params, fit_error, converged, n_points, T.
    """
    n = len(strikes)
    if n < 3:
        return {"params": None, "fit_error": None, "converged": False,
                "n_points": n, "T": T}

    k_arr = np.log(np.array(strikes) / F)
    iv_arr = np.array(ivs)
    w_arr = np.ones(n) if weights is None else np.array(weights)

    # SVI total variance target
    tv_market = iv_arr**2 * T

    def svi_w(k, a, b, rho, m, sig):
        return a + b * (rho * (k - m) + np.sqrt((k - m)**2 + sig**2))

    def objective(params):
        a, b, rho, m, sig = params
        tv_model = svi_w(k_arr, a, b, rho, m, sig)
        iv_model = np.sqrt(np.maximum(tv_model, 1e-10) / T)
        return np.sum(w_arr * (iv_model - iv_arr)**2)

    # Starting point — scale b relative to total variance level
    a0 = float(np.mean(tv_market))
    b0 = max(0.01, a0 * 0.1)  # b proportional to total variance
    x0 = [a0, b0, -0.5, 0.0, 0.1]
    bounds = [(-0.5, max(0.5, a0 * 5)), (0.001, 2.0), (-0.999, 0.999),
              (-1.0, 1.0), (0.001, 2.0)]

    try:
        res = minimize(objective, x0, method="L-BFGS-B", bounds=bounds)
        a, b, rho, m, sig = res.x
        tv_fitted = svi_w(k_arr, a, b, rho, m, sig)
        iv_fitted = np.sqrt(np.maximum(tv_fitted, 1e-10) / T)
        rmse = float(np.sqrt(np.mean((iv_fitted - iv_arr)**2)))
        return {
            "params": {"a": round(a, 6), "b": round(b, 6),
                       "rho": round(rho, 6), "m": round(m, 6),
                       "sigma": round(sig, 6)},
            "fit_error": round(rmse, 6),
            "converged": res.success,
            "n_points": n,
            "T": T,
        }
    except Exception:
        return {"params": None, "fit_error": None, "converged": False,
                "n_points": n, "T": T}


def svi_vol(k: float, params: dict, T: float) -> float:
    """Evaluate SVI implied vol at log-moneyness k."""
    a = params["a"]
    b = params["b"]
    rho = params["rho"]
    m = params["m"]
    sig = params["sigma"]
    w = a + b * (rho * (k - m) + np.sqrt((k - m)**2 + sig**2))
    return float(np.sqrt(max(w, 1e-10) / T))


def check_svi_butterfly_arbitrage(
    params: dict,
    T: float,
    k_grid: list[float] | None = None,
) -> dict:
    """Check SVI fit for butterfly arbitrage via Lee (2004) density condition.

    Args:
        params: SVI parameter dict {a, b, rho, m, sigma}.
        T: Expiry in years.
        k_grid: Log-moneyness values to check.

    Returns:
        Dict with butterfly_free, min_density, violation_range, n_violations.
    """
    if k_grid is None:
        k_grid = np.linspace(-1.0, 1.0, 200)
    k = np.array(k_grid)

    a, b, rho, m, sigma = (params["a"], params["b"], params["rho"],
                            params["m"], params["sigma"])

    z = k - m
    sq = np.sqrt(z**2 + sigma**2)

    w = a + b * (rho * z + sq)
    dw = b * (rho + z / sq)
    d2w = b * sigma**2 / sq**3

    w_safe = np.where(w > 1e-10, w, 1e-10)

    g = ((1 - k * dw / (2 * w_safe))**2
         - dw**2 / 4 * (1 / w_safe + 0.25)
         + d2w / 2)

    min_g = float(g.min())
    violations = k[g < 0]

    return {
        "butterfly_free": min_g >= -1e-8,
        "min_density": round(min_g, 6),
        "violation_range": [] if len(violations) == 0
                           else [round(float(violations.min()), 4),
                                 round(float(violations.max()), 4)],
        "n_violations": int((g < 0).sum()),
    }


def _raw_fit_error(ivs: list[float]) -> float:
    """RMSE of a flat-at-mean-IV approximation."""
    if not ivs:
        return 0.0
    mean_iv = float(np.mean(ivs))
    return float(np.sqrt(np.mean([(iv - mean_iv)**2 for iv in ivs])))


def build_surface(
    quotes: list[OptionQuote],
    S: float,
    r: float,
    q: float = 0.0,
    model: str = "svi",
    iv_model: str = "bs",
) -> VolSurface:
    """Build a full vol surface from market quotes.

    Steps: extract IVs, group by expiry, fit SVI per slice,
    build term structure, check calendar arbitrage.
    """
    if not quotes:
        return VolSurface(
            S=S, r=r, q=q, fit_time=datetime.now().isoformat(),
            slices=[], term_structure=[], calendar_arb=True,
            model=model, extraction_failures=[],
        )

    extracted, failures = extract_iv_surface(quotes, S, r, q, iv_model)

    # Group by expiry
    by_T = {}
    for e in extracted:
        T_val = round(e["T"], 6)
        by_T.setdefault(T_val, []).append(e)

    low_T_warns = []

    slices = []
    F_base = S * np.exp((r - q))  # placeholder, per-T below

    for T_val in sorted(by_T.keys()):
        group = sorted(by_T[T_val], key=lambda x: x["K"])
        strikes = [g["K"] for g in group]
        ivs_list = [g["iv"] for g in group]
        weights = [g["weight"] for g in group]
        F = S * np.exp((r - q) * T_val)

        # ATM IV: nearest to K=S
        atm_idx = min(range(len(strikes)),
                      key=lambda i: abs(strikes[i] - S))
        atm_iv = ivs_list[atm_idx]

        # Skew: finite difference around ATM in log-moneyness
        skew = 0.0
        curvature = 0.0
        if len(strikes) >= 3:
            # Find two strikes nearest ATM on each side
            below = [i for i in range(len(strikes)) if strikes[i] < S]
            above = [i for i in range(len(strikes)) if strikes[i] > S]
            if below and above:
                i_lo = below[-1]
                i_hi = above[0]
                k_lo = np.log(strikes[i_lo] / F)
                k_hi = np.log(strikes[i_hi] / F)
                if abs(k_hi - k_lo) > 1e-10:
                    skew = (ivs_list[i_hi] - ivs_list[i_lo]) / (k_hi - k_lo)

            # Curvature: second finite difference
            if len(strikes) >= 3 and atm_idx > 0 and atm_idx < len(strikes) - 1:
                dk = np.log(strikes[atm_idx + 1] / F) - np.log(strikes[atm_idx] / F)
                if abs(dk) > 1e-10:
                    curvature = (ivs_list[atm_idx + 1] - 2 * ivs_list[atm_idx]
                                 + ivs_list[atm_idx - 1]) / (dk**2)

        # SVI fit (with minimum T threshold)
        svi_params = None
        fit_error = _raw_fit_error(ivs_list)
        svi_skip = None
        use_svi = (model == "svi" and len(strikes) >= 5
                   and T_val >= SVI_MIN_T)

        if use_svi:
            svi_result = fit_svi_slice(strikes, ivs_list, F, T_val, weights)
            if svi_result["converged"]:
                fit_error = svi_result["fit_error"]
                svi_params = svi_result["params"]
        elif model == "svi" and T_val < SVI_MIN_T and len(strikes) >= 5:
            svi_skip = f"T={T_val:.4f} < SVI_MIN_T={SVI_MIN_T}"
            low_T_warns.append(svi_skip)

        # Butterfly check
        bfly_arb = False
        min_dens = 0.0
        if svi_params is not None:
            bfly = check_svi_butterfly_arbitrage(svi_params, T_val)
            bfly_arb = not bfly["butterfly_free"]
            min_dens = bfly["min_density"]

        slices.append(SurfaceSlice(
            T=T_val, strikes=strikes, ivs=ivs_list,
            atm_iv=round(atm_iv, 6),
            skew=round(skew, 6),
            smile_curvature=round(curvature, 6),
            fit_error=round(fit_error, 6),
            svi_params=svi_params,
            svi_skipped_reason=svi_skip,
            butterfly_arb=bfly_arb,
            min_density=min_dens,
        ))

    # Term structure
    term_structure = []
    for sl in slices:
        tv = sl.atm_iv**2 * sl.T
        term_structure.append({
            "T": sl.T, "atm_iv": sl.atm_iv,
            "total_variance": round(tv, 6),
        })

    # Calendar arbitrage check
    calendar_arb = True
    for i in range(len(term_structure) - 1):
        if term_structure[i + 1]["total_variance"] < \
           term_structure[i]["total_variance"] - 1e-6:
            calendar_arb = False
            break

    any_bfly = any(sl.butterfly_arb for sl in slices)

    return VolSurface(
        S=S, r=r, q=q, fit_time=datetime.now().isoformat(),
        slices=slices, term_structure=term_structure,
        calendar_arb=calendar_arb, model=model,
        extraction_failures=failures,
        any_butterfly_arb=any_bfly,
        low_T_warnings=low_T_warns,
    )


def interpolate_vol(
    surface: VolSurface,
    K: float,
    T: float,
) -> float | None:
    """Interpolate implied vol at arbitrary (K, T) from a fitted surface.

    Uses total variance interpolation between expiry slices.
    """
    if len(surface.slices) < 2:
        return None

    S = surface.S
    r = surface.r
    q = surface.q

    def _slice_vol(sl, K_target):
        """Get vol at K from a single slice."""
        F = S * np.exp((r - q) * sl.T)
        k = np.log(K_target / F)
        if sl.svi_params is not None:
            return svi_vol(k, sl.svi_params, sl.T)
        # Linear interpolation in log-moneyness
        if len(sl.strikes) < 2:
            return sl.ivs[0]
        k_arr = [np.log(s / F) for s in sl.strikes]
        return float(np.interp(k, k_arr, sl.ivs))

    Ts = [sl.T for sl in surface.slices]

    # Find surrounding slices
    if T <= Ts[0]:
        return _slice_vol(surface.slices[0], K)
    if T >= Ts[-1]:
        return _slice_vol(surface.slices[-1], K)

    for i in range(len(Ts) - 1):
        if Ts[i] <= T <= Ts[i + 1]:
            T1, T2 = Ts[i], Ts[i + 1]
            iv1 = _slice_vol(surface.slices[i], K)
            iv2 = _slice_vol(surface.slices[i + 1], K)
            # Interpolate in total variance
            w1 = iv1**2 * T1
            w2 = iv2**2 * T2
            w = w1 + (T - T1) / (T2 - T1) * (w2 - w1)
            return float(np.sqrt(max(w, 1e-10) / T))
