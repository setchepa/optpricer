"""Scenario shock engine: reprice options under parameter shocks."""

import numpy as np
from dataclasses import dataclass

from engine.models.black_scholes import bs_price, bs_greeks
from engine.models.crr import crr_price, crr_greeks
from engine.analytics import CRR_BATCH_N


@dataclass
class Shock:
    """A single scenario shock. None = no change."""
    dS: float | None = None
    dS_pct: float | None = None
    dsigma: float | None = None
    dsigma_pct: float | None = None
    dT: float | None = None
    dr: float | None = None
    label: str = ""


@dataclass
class ScenarioResult:
    """Result for a single contract under a single shock."""
    label: str
    S_shocked: float
    sigma_shocked: float
    T_shocked: float
    r_shocked: float
    price_base: float
    price_shocked: float
    pnl: float
    pnl_pct: float | None
    delta_base: float
    delta_shocked: float
    pnl_attribution: dict | None = None


STANDARD_SHOCKS = {
    "spot_dn_10": Shock(dS_pct=-0.10, label="spot -10%"),
    "spot_dn_5": Shock(dS_pct=-0.05, label="spot -5%"),
    "spot_up_5": Shock(dS_pct=+0.05, label="spot +5%"),
    "spot_up_10": Shock(dS_pct=+0.10, label="spot +10%"),
    "vol_up_5": Shock(dsigma=+0.05, label="vol +5 pts"),
    "vol_dn_5": Shock(dsigma=-0.05, label="vol -5 pts"),
    "vol_up_25pct": Shock(dsigma_pct=+0.25, label="vol +25%"),
    "vol_dn_25pct": Shock(dsigma_pct=-0.25, label="vol -25%"),
    "one_day": Shock(dT=-1 / 365, label="1 day passes"),
    "one_week": Shock(dT=-5 / 252, label="1 week passes"),
    "one_month": Shock(dT=-1 / 12, label="1 month passes"),
    "rates_up_100bp": Shock(dr=+0.01, label="rates +100bp"),
    "rates_dn_100bp": Shock(dr=-0.01, label="rates -100bp"),
    "crisis": Shock(dS_pct=-0.20, dsigma=+0.15, label="crisis: spot -20%, vol +15pts"),
    "rally": Shock(dS_pct=+0.15, dsigma=-0.05, label="rally: spot +15%, vol -5pts"),
}


def apply_shock(
    S: float,
    sigma: float,
    T: float,
    r: float,
    shock: Shock,
) -> tuple[float, float, float, float]:
    """Apply a shock to base parameters.

    Absolute changes take precedence over percentage changes.
    Returns (S_new, sigma_new, T_new, r_new) with safety clamps.
    """
    # Spot
    S_new = S
    if shock.dS is not None:
        S_new = S + shock.dS
    elif shock.dS_pct is not None:
        S_new = S * (1 + shock.dS_pct)
    S_new = max(S_new, 0.01)

    # Vol
    sigma_new = sigma
    if shock.dsigma is not None:
        sigma_new = sigma + shock.dsigma
    elif shock.dsigma_pct is not None:
        sigma_new = sigma * (1 + shock.dsigma_pct)
    sigma_new = max(sigma_new, 0.001)

    # Time
    T_new = T
    if shock.dT is not None:
        T_new = T + shock.dT
    T_new = max(T_new, 0.0)

    # Rate
    r_new = r
    if shock.dr is not None:
        r_new = r + shock.dr

    return S_new, sigma_new, T_new, r_new


def _price_model(S, K, T, r, sigma, q, option_type, model):
    """Price using the specified model."""
    if model == "crr":
        return crr_price(S=S, K=K, T=max(T, 1e-10), r=r, sigma=sigma,
                         q=q, option_type=option_type, N=CRR_BATCH_N)
    return bs_price(S=S, K=K, T=max(T, 1e-10), r=r, sigma=sigma,
                    q=q, option_type=option_type)


def _greeks_model(S, K, T, r, sigma, q, option_type, model):
    """Get Greeks using the specified model."""
    if model == "crr":
        return crr_greeks(S=S, K=K, T=max(T, 1e-10), r=r, sigma=sigma,
                          q=q, option_type=option_type, N=CRR_BATCH_N)
    return bs_greeks(S=S, K=K, T=max(T, 1e-10), r=r, sigma=sigma,
                     q=q, option_type=option_type, second_order=True)


def _compute_attribution(greeks_base: dict, dS: float,
                         dsigma: float, dT: float, pnl: float) -> dict:
    """Second-order P&L attribution with cross-Greeks.

    Components: delta, gamma, vega, theta, vanna, volga.
    For small shocks: explained_pct > 99%.
    For large joint shocks: Taylor residual grows with shock magnitude.
    """
    delta = greeks_base.get("delta", 0.0)
    gamma = greeks_base.get("gamma", 0.0)
    vega = greeks_base.get("vega", 0.0)
    theta = greeks_base.get("theta", 0.0)
    vanna = greeks_base.get("vanna", 0.0)
    volga = greeks_base.get("volga", 0.0)

    delta_pnl = delta * dS
    gamma_pnl = 0.5 * gamma * dS**2
    vega_pnl = vega * dsigma * 100
    theta_pnl = theta * (-dT * 365)
    vanna_pnl = vanna * dS * dsigma
    volga_pnl = 0.5 * volga * dsigma**2

    total_attributed = (delta_pnl + gamma_pnl + vega_pnl +
                        theta_pnl + vanna_pnl + volga_pnl)
    residual = pnl - total_attributed

    if abs(pnl) > 1e-8:
        pct_of_pnl = round(total_attributed / pnl * 100, 1)
        residual_pct = round(residual / pnl * 100, 1)
        converges = abs(residual) < abs(pnl) * 0.30
    else:
        pct_of_pnl = 100.0
        residual_pct = 0.0
        converges = True

    return {
        "delta_pnl": round(delta_pnl, 5),
        "gamma_pnl": round(gamma_pnl, 5),
        "vega_pnl": round(vega_pnl, 5),
        "theta_pnl": round(theta_pnl, 5),
        "vanna_pnl": round(vanna_pnl, 5),
        "volga_pnl": round(volga_pnl, 5),
        "total_attributed": round(total_attributed, 5),
        "residual": round(residual, 5),
        "pct_of_pnl": pct_of_pnl,
        "residual_pct": residual_pct,
        "converges": converges,
    }


def run_scenario(
    S: float,
    K: float,
    T: float,
    r: float,
    sigma: float,
    q: float = 0.0,
    option_type: str = "call",
    model: str = "bs",
    shocks: list[Shock] | None = None,
) -> list[ScenarioResult]:
    """Price a contract under base params and each shock.

    Returns list of ScenarioResult, one per shock.
    """
    if shocks is None or len(shocks) == 0:
        shocks = [Shock(label="base")]

    base_price = _price_model(S, K, T, r, sigma, q, option_type, model)
    base_greeks = _greeks_model(S, K, T, r, sigma, q, option_type, model)
    base_delta = base_greeks["delta"]

    results = []
    for shock in shocks:
        S_s, sig_s, T_s, r_s = apply_shock(S, sigma, T, r, shock)

        price_s = _price_model(S_s, K, T_s, r_s, sig_s, q,
                               option_type, model)
        greeks_s = _greeks_model(S_s, K, T_s, r_s, sig_s, q,
                                 option_type, model)

        pnl = price_s - base_price
        pnl_pct = round(pnl / base_price, 6) if abs(base_price) > 1e-8 else None

        # P&L attribution
        attr = _compute_attribution(
            base_greeks, S_s - S, sig_s - sigma, T_s - T, pnl)

        results.append(ScenarioResult(
            label=shock.label,
            S_shocked=round(S_s, 4),
            sigma_shocked=round(sig_s, 6),
            T_shocked=round(T_s, 6),
            r_shocked=round(r_s, 6),
            price_base=round(base_price, 8),
            price_shocked=round(price_s, 8),
            pnl=round(pnl, 8),
            pnl_pct=pnl_pct,
            delta_base=round(base_delta, 8),
            delta_shocked=round(greeks_s["delta"], 8),
            pnl_attribution=attr,
        ))

    return results


def run_scenario_batch(
    contracts: list[dict],
    shocks: list[Shock],
) -> list[dict]:
    """Run multiple contracts through multiple shocks.

    Returns list of dicts with contract_params and results.
    """
    output = []
    for contract in contracts:
        results = run_scenario(
            S=contract["S"], K=contract["K"], T=contract["T"],
            r=contract["r"], sigma=contract["sigma"],
            q=contract.get("q", 0.0),
            option_type=contract.get("option_type", "call"),
            model=contract.get("model", "bs"),
            shocks=shocks,
        )
        output.append({
            "contract_params": contract,
            "results": results,
        })
    return output


def standard_risk_report(
    S: float,
    K: float,
    T: float,
    r: float,
    sigma: float,
    q: float = 0.0,
    option_type: str = "call",
    model: str = "bs",
    shock_names: list[str] | None = None,
) -> dict:
    """Run a contract through STANDARD_SHOCKS and return a structured report."""
    if shock_names is None:
        shocks_to_run = list(STANDARD_SHOCKS.values())
    else:
        shocks_to_run = [STANDARD_SHOCKS[n] for n in shock_names
                         if n in STANDARD_SHOCKS]

    results = run_scenario(S=S, K=K, T=T, r=r, sigma=sigma, q=q,
                           option_type=option_type, model=model,
                           shocks=shocks_to_run)

    base_price = results[0].price_base if results else 0
    base_greeks_dict = _greeks_model(S, K, T, r, sigma, q,
                                     option_type, model)

    scenarios = []
    for res in results:
        scenarios.append({
            "label": res.label,
            "pnl": res.pnl,
            "pnl_pct": res.pnl_pct,
            "S_shocked": res.S_shocked,
            "sigma_shocked": res.sigma_shocked,
            "price_shocked": res.price_shocked,
            "delta_shocked": res.delta_shocked,
            "pnl_attribution": res.pnl_attribution,
        })

    pnls = [s["pnl"] for s in scenarios]
    worst = min(scenarios, key=lambda s: s["pnl"]) if scenarios else None
    best = max(scenarios, key=lambda s: s["pnl"]) if scenarios else None

    any_diverges = any(
        s["pnl_attribution"] and not s["pnl_attribution"].get("converges", True)
        for s in scenarios
    )

    return {
        "base_price": round(base_price, 8),
        "base_greeks": {k: v for k, v in base_greeks_dict.items()
                        if isinstance(v, (int, float))},
        "scenarios": scenarios,
        "worst_case": worst,
        "best_case": best,
        "pnl_range": {
            "min_pnl": round(min(pnls), 8) if pnls else 0,
            "max_pnl": round(max(pnls), 8) if pnls else 0,
            "range": round(max(pnls) - min(pnls), 8) if pnls else 0,
        },
        "attribution_warning": (
            "One or more scenarios have large shocks where Taylor series "
            "attribution does not converge well (residual > 30% of P&L). "
            "Use exact price_shocked for risk decisions."
        ) if any_diverges else None,
    }
