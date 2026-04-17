"""Batch endpoints: /greeks/batch, /iv/batch."""

from fastapi import APIRouter
from api.models.requests import GreeksBatchRequest, IVBatchRequest
from api.models.responses import GreeksBatchResponse, IVBatchResponse

router = APIRouter(tags=["Batch"])

CRR_N_MAX = 150


@router.post("/greeks/batch", response_model=GreeksBatchResponse,
             summary="Batch Greeks")
async def greeks_batch(body: GreeksBatchRequest):
    from engine.models.black_scholes import bs_greeks
    from engine.models.black76 import b76_greeks
    from engine.models.bachelier import bachelier_greeks
    from engine.models.crr import crr_greeks

    N = min(body.N, CRR_N_MAX) if body.model == "crr" else None

    results = []
    for i, c in enumerate(body.contracts):
        try:
            p = c.model_dump()
            p["second_order"] = body.second_order
            if body.model == "bs":
                g = bs_greeks(**p)
            elif body.model == "black76":
                g = b76_greeks(F=p["S"], K=p["K"], T=p["T"], r=p["r"],
                               sigma=p["sigma"], option_type=p["option_type"],
                               second_order=p["second_order"])
            elif body.model == "bachelier":
                g = bachelier_greeks(F=p["S"], K=p["K"], T=p["T"], r=p["r"],
                                     sigma_n=p["sigma"], option_type=p["option_type"])
            elif body.model == "crr":
                g = crr_greeks(S=p["S"], K=p["K"], T=p["T"], r=p["r"],
                               sigma=p["sigma"], q=p["q"],
                               option_type=p["option_type"], N=N)
            else:
                g = bs_greeks(**p)
            results.append({"index": i, **{k: g.get(k) for k in
                           ["price", "delta", "gamma", "theta", "vega", "rho"]}})
        except Exception as e:
            results.append({"index": i, "price": None, "delta": None,
                            "gamma": None, "theta": None, "vega": None,
                            "rho": None, "error": str(e)})

    return {"model": body.model, "count": len(results), "results": results}


@router.post("/iv/batch", response_model=IVBatchResponse,
             summary="Batch implied volatility")
async def iv_batch(body: IVBatchRequest):
    from engine.iv_solver_vectorized import solve_iv_batch_vec
    from engine.iv_solver import solve_iv_batch

    contracts = [{**c.model_dump(), "model": body.model, "S_or_F": c.S}
                 for c in body.contracts]

    if body.model in ("bs", "black76"):
        raw = solve_iv_batch_vec(contracts)
    else:
        raw = solve_iv_batch(contracts)

    results = [{"index": i, "iv": r.get("iv"),
                "converged": r.get("converged", False),
                "method": r.get("method"), "error": r.get("error")}
               for i, r in enumerate(raw)]

    return {"model": body.model, "count": len(results),
            "converged_count": sum(1 for r in results if r["converged"]),
            "results": results}
