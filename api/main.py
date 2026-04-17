"""FastAPI application entry point."""

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from contextlib import asynccontextmanager
import time
import logging

from api.config import get_settings
from api.routers import pricing, batch, analytics, health

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Options API starting up")
    yield
    logger.info("Options API shutting down")


settings = get_settings()

app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
    description="Open-source options pricing & analytics API.",
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
)

app.add_middleware(CORSMiddleware,
                   allow_origins=["*"], allow_methods=["POST", "GET"],
                   allow_headers=["*"])


@app.middleware("http")
async def add_timing(request: Request, call_next):
    t0 = time.perf_counter()
    response = await call_next(request)
    ms = round((time.perf_counter() - t0) * 1000, 2)
    response.headers["X-Response-Time-Ms"] = str(ms)
    return response


@app.exception_handler(Exception)
async def global_handler(request: Request, exc: Exception):
    logger.error(f"Unhandled: {exc}", exc_info=True)
    return JSONResponse(status_code=500,
                        content={"error": "internal_server_error",
                                 "detail": "An unexpected error occurred.",
                                 "code": "INTERNAL_ERROR"})


app.include_router(health.router)
app.include_router(pricing.router)
app.include_router(batch.router)
app.include_router(analytics.router)
