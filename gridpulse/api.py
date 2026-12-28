"""Offline FastAPI endpoints for a fixed, reproducible synthetic backtest."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Callable

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from .evaluation import Experiment, run_experiment

STATIC_DIR = Path(__file__).resolve().parent.parent / "static"


@lru_cache(maxsize=1)
def demo_experiment() -> Experiment:
    return run_experiment()


def create_app(experiment: Callable[[], Experiment] = demo_experiment) -> FastAPI:
    app = FastAPI(
        title="GridPulse", version="1.0.0",
        description="Synthetic day-ahead load forecasts, held-out metrics and residual anomaly alerts. Offline demo only.",
    )
    app.mount("/assets", StaticFiles(directory=STATIC_DIR), name="assets")

    @app.get("/", include_in_schema=False)
    def home() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    @app.get("/api/health")
    def health() -> dict:
        # No training work on liveness route.
        return {"status": "ready", "mode": "offline synthetic backtest"}

    @app.get("/api/summary")
    def summary() -> dict:
        return experiment().report

    @app.get("/api/dates")
    def dates() -> dict:
        e = experiment()
        return {"dates": e.dates, "default_date": e.default_date}

    @app.get("/api/forecast")
    def forecast(date: str) -> dict:
        try:
            return experiment().day(date)
        except ValueError as error:
            raise HTTPException(status_code=422, detail=str(error)) from error

    return app


app = create_app()
