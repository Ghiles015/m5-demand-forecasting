"""API REST de prévision et de recommandation de stock.

Lancement local :   uvicorn api.main:app --reload
Documentation :     http://localhost:8000/docs  (générée automatiquement par FastAPI)
"""
from __future__ import annotations

import sys
from functools import lru_cache
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from m5.service import ForecastService, SeriesNotFound  # noqa: E402

app = FastAPI(
    title="M5 Demand Forecasting API",
    description="Prévisions de ventes à 28 jours (LightGBM) et recommandations de stock pour 30 490 produits Walmart.",
    version="1.0.0",
)


@lru_cache
def service() -> ForecastService:
    return ForecastService()


class Point(BaseModel):
    date: str
    units: float


class ForecastResponse(BaseModel):
    item_id: str
    store_id: str
    dept_id: str
    cat_id: str
    avg_price: float
    total_next_28_days: float
    forecast: list[Point]
    history: list[Point]


class StockResponse(BaseModel):
    item_id: str
    store_id: str
    service_level: float
    on_hand: float
    forecast_week: float
    safety_stock: float
    target_stock: float
    order_quantity: float
    stock_value: float


@app.get("/health")
def health():
    s = service()
    return {"status": "ok", "n_series": len(s.series), "last_known_date": s.metrics.get("last_known_date")}


@app.get("/stores")
def stores():
    return service().stores()


@app.get("/series")
def series(store_id: str | None = None, q: str | None = Query(None, description="filtre sur item_id"),
           limit: int = Query(50, le=500)):
    return service().list_series(store_id, q, limit)


@app.get("/forecast/{item_id}/{store_id}", response_model=ForecastResponse)
def forecast(item_id: str, store_id: str, history_days: int = Query(56, ge=0, le=112)):
    try:
        return service().forecast(item_id, store_id, history_days)
    except SeriesNotFound as e:
        raise HTTPException(status_code=404, detail=str(e)) from e


@app.get("/stock/{item_id}/{store_id}", response_model=StockResponse)
def stock(item_id: str, store_id: str, service_level: float = Query(0.95, ge=0.5, lt=1.0),
          on_hand: float = Query(0.0, ge=0)):
    try:
        return service().stock(item_id, store_id, service_level, on_hand)
    except SeriesNotFound as e:
        raise HTTPException(status_code=404, detail=str(e)) from e


@app.get("/metrics")
def metrics():
    return service().model_metrics()
