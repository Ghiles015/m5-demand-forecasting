"""Couche métier de l'API et du dashboard : lit les artefacts et répond aux questions.

Séparée de FastAPI / Streamlit pour être testable sans serveur web.
Les prévisions sont pré-calculées (batch) : c'est le mode de fonctionnement
habituel en retail, où l'on prévoit chaque nuit et où l'API sert des résultats
déjà calculés, en quelques millisecondes.
"""
from __future__ import annotations

import json
import os
from functools import cached_property
from pathlib import Path

import numpy as np
import pandas as pd

from . import data, inventory

DEFAULT_ARTIFACTS = Path(os.environ.get("ARTIFACTS_DIR", Path(__file__).resolve().parents[2] / "artifacts"))


class SeriesNotFound(KeyError):
    pass


class ForecastService:
    def __init__(self, artifacts_dir: Path | str | None = None):
        self.dir = Path(artifacts_dir or DEFAULT_ARTIFACTS)
        if not (self.dir / "metrics.json").exists():
            raise FileNotFoundError(
                f"Artefacts introuvables dans {self.dir}. Lance le notebook 03 (Kaggle) ou "
                "`python flows/training_flow.py` pour les générer."
            )
        self.series = data.load_frame(self.dir / "series").reset_index(drop=True)
        self.series["key"] = self.series["item_id"] + "|" + self.series["store_id"]
        self._index = pd.Series(self.series.index, index=self.series["key"])
        self.history = data.load_frame(self.dir / "history")
        self.future = data.load_frame(self.dir / "forecast_future")
        self.metrics = json.loads((self.dir / "metrics.json").read_text())

    # --- utilitaires ---------------------------------------------------------
    def _row(self, item_id: str, store_id: str) -> pd.Series:
        key = f"{item_id}|{store_id}"
        if key not in self._index:
            raise SeriesNotFound(f"Série inconnue : {item_id} / {store_id}")
        return self.series.loc[self._index[key]]

    @cached_property
    def k(self) -> np.ndarray:
        """Incertitude calibrée sur la validation (voir inventory.calibrate_k)."""
        b = np.load(self.dir / "backtest.npz")
        groups = (self.series["store_id"] + "_" + self.series["dept_id"]).to_numpy()
        return inventory.calibrate_k(b["valid_actual"], b["valid_lightgbm"], groups)

    def _optional_csv(self, name: str) -> pd.DataFrame | None:
        p = self.dir / name
        return pd.read_csv(p) if p.exists() else None

    # --- requêtes ------------------------------------------------------------
    def stores(self) -> list[str]:
        return sorted(self.series["store_id"].unique())

    def list_series(self, store_id: str | None = None, query: str | None = None, limit: int = 50) -> list[dict]:
        s = self.series
        if store_id:
            s = s[s["store_id"] == store_id]
        if query:
            s = s[s["item_id"].str.contains(query, case=False)]
        cols = ["item_id", "dept_id", "cat_id", "store_id", "state_id", "avg_price"]
        return s[cols].head(limit).to_dict(orient="records")

    def forecast(self, item_id: str, store_id: str, history_days: int = 56) -> dict:
        row = self._row(item_id, store_id)
        fut = self.future[self.future["id"] == row["id"]].sort_values("date")
        hist = self.history[self.history["id"] == row["id"]].sort_values("date").tail(history_days)
        return {
            "item_id": item_id, "store_id": store_id, "dept_id": row["dept_id"], "cat_id": row["cat_id"],
            "avg_price": round(float(row["avg_price"]), 2),
            "forecast": [{"date": str(pd.Timestamp(d).date()), "units": round(float(v), 3)}
                         for d, v in zip(fut["date"], fut["forecast"])],
            "history": [{"date": str(pd.Timestamp(d).date()), "units": float(v)}
                        for d, v in zip(hist["date"], hist["sales"])],
            "total_next_28_days": round(float(fut["forecast"].sum()), 2),
        }

    def stock(self, item_id: str, store_id: str, service_level: float = 0.95, on_hand: float = 0.0) -> dict:
        if not 0.5 <= service_level < 1:
            raise ValueError("service_level doit être compris entre 0.5 et 0.999")
        row = self._row(item_id, store_id)
        fut = self.future[self.future["id"] == row["id"]].sort_values("date")["forecast"].to_numpy()
        rec = inventory.recommend(fut, float(self.k[row.name]), service_level, on_hand)
        return {"item_id": item_id, "store_id": store_id, "on_hand": on_hand,
                "stock_value": round(rec["target_stock"] * float(row["avg_price"]), 2), **rec}

    def model_metrics(self) -> dict:
        keys = ["summary", "train_infos", "n_series", "last_known_date", "reference_baseline", "inventory"]
        return {k: self.metrics[k] for k in keys if k in self.metrics}

    def drift(self) -> pd.DataFrame | None:
        return self._optional_csv("drift_report.csv")

    def shap_importance(self) -> pd.DataFrame | None:
        return self._optional_csv("shap_importance.csv")

    def store_forecast(self, store_id: str) -> pd.DataFrame:
        """Prévision totale du magasin par jour (somme des produits)."""
        ids = self.series.loc[self.series["store_id"] == store_id, "id"]
        f = self.future[self.future["id"].isin(ids)].groupby("date")["forecast"].sum()
        h = self.history[self.history["id"].isin(ids)].groupby("date")["sales"].sum()
        return pd.concat([h.rename("history"), f.rename("forecast")], axis=1).reset_index()
