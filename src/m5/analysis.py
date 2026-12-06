"""Analyses après entraînement : stocks, explicabilité (SHAP), drift.

Écrit des CSV dans le dossier d'artefacts et renvoie un résumé chiffré
(ajouté à metrics.json). Utilisé par le notebook 03 et par le flow Prefect.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from . import explain, inventory, monitoring
from .backtest import HORIZON
from .features import MAX_LOOKBACK, feature_columns
from .pipeline import RunResult


def inventory_analysis(run_result: RunResult, sales: pd.DataFrame, reference_baseline: str = "ma28_x_weekday",
                       price: np.ndarray | None = None) -> tuple[pd.DataFrame, dict]:
    """Compare le stock nécessaire avec LightGBM vs la baseline, à taux de service égal."""
    groups = (sales["store_id"].astype(str) + "_" + sales["dept_id"].astype(str)).to_numpy()
    va, ta = run_result.actuals["valid_3"], run_result.actuals["test"]
    names = {"lightgbm": "lightgbm", reference_baseline: reference_baseline}
    ks = {n: inventory.calibrate_k(va, run_result.forecasts["valid_3"][n], groups) for n in names}
    fcs = {n: run_result.forecasts["test"][n] for n in names}
    front = inventory.frontier(ta, fcs, ks, price)

    summary = {"reference_baseline": reference_baseline}
    for fr in (0.95, 0.98):
        need = inventory.stock_needed_at(front, fr)
        lgb, base = need.get("lightgbm"), need.get(reference_baseline)
        if lgb and base and not np.isnan(lgb) and not np.isnan(base):
            summary[f"stock_value_reduction_at_fill_{int(fr * 100)}"] = round(1 - lgb / base, 4)
    at95 = front[np.isclose(front["service_level_target"], 0.95)].set_index("model")
    for n in names:
        summary[f"{n}_stockout_rate_at_95"] = round(float(at95.loc[n, "stockout_rate"]), 4)
        summary[f"{n}_lost_sales_value_at_95"] = round(float(at95.loc[n, "lost_sales_value"]), 2)
        summary[f"{n}_leftover_value_at_95"] = round(float(at95.loc[n, "leftover_value"]), 2)
    return front, summary


def shap_analysis(run_result: RunResult, sample: int = 20_000, seed: int = 0):
    """Valeurs SHAP du modèle final sur un échantillon des prévisions futures (produits en rayon).

    On explique les prévisions réellement servies par l'API (les 28 jours à venir).
    """
    model = run_result.final_model
    if model is None:
        return None, None, None
    b = run_result.builder
    df = b.frame(b.last_day - HORIZON + 1, b.last_day)
    df = df[df["released"]]
    df = df.sample(min(sample, len(df)), random_state=seed)
    contrib = explain.shap_values(model, df)
    if contrib is None:
        return None, None, df
    return explain.shap_importance(contrib), contrib, df


def drift_analysis(run_result: RunResult) -> pd.DataFrame:
    """PSI des features : période d'entraînement du modèle final vs les 28 jours à prévoir."""
    b = run_result.builder
    last_known = b.last_day - HORIZON
    ref = b.frame(max(b.first_day + MAX_LOOKBACK, last_known - 364), last_known - HORIZON)
    cur = b.frame(last_known + 1, b.last_day)
    ref, cur = ref[ref["released"]], cur[cur["released"]]
    # Les variables de calendrier et l'âge du produit changent par construction : on ne les suit pas.
    time_driven = {"wday", "month", "mday", "week", "days_since_release"}
    numeric = [c for c in feature_columns()
               if c not in time_driven and pd.api.types.is_numeric_dtype(ref[c])]
    return monitoring.drift_report(ref, cur, numeric)


def run_all(run_result: RunResult, sales: pd.DataFrame, out_dir: Path,
            reference_baseline: str = "ma28_x_weekday") -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    extra = {}

    b = run_result.builder
    test_cols = slice(b.last_day - 2 * HORIZON - b.first_day + 1, b.last_day - HORIZON - b.first_day + 1)
    with np.errstate(invalid="ignore"):
        price = np.nan_to_num(np.nanmean(np.where(np.isnan(b.P[:, test_cols]), np.nan, b.P[:, test_cols]), axis=1))
    front, inv = inventory_analysis(run_result, sales, reference_baseline, price)
    front.to_csv(out / "inventory_frontier.csv", index=False)
    extra["inventory"] = inv

    imp, _, _ = shap_analysis(run_result)
    if imp is not None:
        imp.to_csv(out / "shap_importance.csv", index=False)
        extra["shap_top10"] = imp.head(10)[["feature", "share"]].round(4).to_dict(orient="records")
        extra["shap_by_group"] = imp.groupby("group")["share"].sum().round(4).to_dict()

    drift = drift_analysis(run_result)
    drift.to_csv(out / "drift_report.csv", index=False)
    extra["drift_alerts"] = drift.loc[drift["status"] == "alerte", "feature"].tolist()

    perf = monitoring.weekly_performance(run_result.actuals["test"], run_result.forecasts["test"]["lightgbm"])
    perf.to_csv(out / "weekly_performance.csv", index=False)
    extra["test_weekly_wape"] = perf["wape"].round(4).tolist()
    return extra
