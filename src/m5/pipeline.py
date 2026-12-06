"""Pipeline de modélisation de bout en bout.

Utilisé à l'identique par le notebook 03 (sur Kaggle) et par le flow Prefect
(flows/training_flow.py). Chaque fonction fait une seule chose et renvoie des
objets simples, pour pouvoir être enchaînée dans un notebook comme dans un flow.

Schéma d'entraînement pour un fold dont la coupure est le jour C :
    [ entraînement : C-28-train_days ... C-28 ] [ arrêt précoce : C-27 ... C ] [ prévision : C+1 ... C+28 ]
L'arrêt précoce se fait sur les 28 derniers jours connus, jamais sur la
fenêtre évaluée : le score rapporté reste honnête.
"""
from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from . import baselines, data
from .backtest import HORIZON, fold_evaluator, make_folds, price_matrix, score_forecasts
from .features import MAX_LOOKBACK, FeatureBuilder, feature_columns
from .model import DEFAULT_PARAMS, DemandModel


@dataclass
class TrainConfig:
    train_days: int = 420  # jours d'historique utilisés comme lignes d'entraînement
    num_boost_round: int = 1500
    early_stopping_rounds: int = 50
    sample_frac: float = 1.0  # < 1 pour accélérer (sous-échantillonnage des lignes)
    backend: str = "auto"
    params: dict = field(default_factory=lambda: dict(DEFAULT_PARAMS))
    seed: int = 42

    @classmethod
    def fast(cls, **kw) -> "TrainConfig":
        """Réglage rapide (~3x plus rapide) pour itérer ou tourner sur un PC modeste."""
        params = dict(DEFAULT_PARAMS, learning_rate=0.1, num_leaves=63)
        return cls(train_days=300, num_boost_round=800, sample_frac=0.5, params=params, **kw)


def load_inputs(data_dir: Path | None = None, stores: list[str] | None = None):
    """Charge les CSV M5 ; `stores` permet de travailler sur un sous-ensemble de magasins."""
    calendar = data.load_calendar(data_dir)
    prices = data.load_prices(data_dir)
    sales = data.load_sales(data_dir)
    if stores:
        sales = sales[sales["store_id"].isin(stores)].reset_index(drop=True)
        prices = prices[prices["store_id"].isin(stores)]
        for c in sales.select_dtypes("category"):
            sales[c] = sales[c].cat.remove_unused_categories()
    return sales, calendar, prices


def make_builder(sales, calendar, prices, first_cutoff: int, last_day: int, cfg: TrainConfig) -> FeatureBuilder:
    """Fenêtre de features couvrant le fold le plus ancien jusqu'au dernier jour à prévoir."""
    first_day = max(1, first_cutoff - HORIZON - cfg.train_days - MAX_LOOKBACK + 1)
    return FeatureBuilder(sales, calendar, prices, first_day, last_day)


def _train_rows(df: pd.DataFrame) -> pd.DataFrame:
    """Lignes utilisables pour apprendre : produit en rayon, vente connue, hors Noël."""
    return df[df["released"] & df["sales"].notna() & (df["is_christmas"] == 0)]


def train_fold(builder: FeatureBuilder, cutoff: int, cfg: TrainConfig, early_stopping: bool = True,
               num_boost_round: int | None = None, log=print) -> tuple[DemandModel, np.ndarray, dict]:
    """Entraîne un modèle avec les données jusqu'au jour `cutoff` et prévoit les 28 jours suivants.

    Renvoie (modèle, prévision n_series x 28, infos).
    """
    t0 = time.time()
    feats = feature_columns()
    train_end = cutoff - HORIZON if early_stopping else cutoff
    train_start = max(builder.first_day + MAX_LOOKBACK, train_end - cfg.train_days + 1)
    train = _train_rows(builder.frame(train_start, train_end))
    if cfg.sample_frac < 1:
        train = train.sample(frac=cfg.sample_frac, random_state=cfg.seed)
    val = _train_rows(builder.frame(train_end + 1, cutoff)) if early_stopping else None
    log(f"[cutoff d_{cutoff}] {len(train):,} lignes d'entraînement (d_{train_start}–d_{train_end})")

    model = DemandModel(features=feats, backend=cfg.backend, params=dict(cfg.params))
    model.fit(train[feats], train["sales"].to_numpy(),
              None if val is None else val[feats], None if val is None else val["sales"].to_numpy(),
              num_boost_round=num_boost_round or cfg.num_boost_round,
              early_stopping_rounds=cfg.early_stopping_rounds)
    del train, val

    fc = forecast_window(model, builder, cutoff)
    info = {"cutoff": cutoff, "train_start": train_start, "train_end": train_end,
            "best_iteration": model.best_iteration, "minutes": round((time.time() - t0) / 60, 1),
            "backend": model.backend}
    log(f"[cutoff d_{cutoff}] terminé en {info['minutes']} min, {model.best_iteration} itérations")
    return model, fc, info


def forecast_window(model: DemandModel, builder: FeatureBuilder, cutoff: int) -> np.ndarray:
    """Prévision des jours cutoff+1 ... cutoff+28 pour toutes les séries (n x 28)."""
    df = builder.frame(cutoff + 1, cutoff + HORIZON)
    pred = model.predict(df).reshape(builder.n_series, HORIZON)
    released = df["released"].to_numpy().reshape(builder.n_series, HORIZON)
    christmas = df["is_christmas"].to_numpy().reshape(builder.n_series, HORIZON) == 1
    pred[~released | christmas] = 0.0
    return pred


def baseline_forecasts(sales: pd.DataFrame, cutoff: int, names: list[str] | None = None) -> dict[str, np.ndarray]:
    Y = sales[data.day_columns(sales)].to_numpy(dtype=np.float32)[:, :cutoff]
    names = names or list(baselines.BASELINES)
    return {n: np.clip(baselines.BASELINES[n](Y, HORIZON), 0, None) for n in names}


@dataclass
class RunResult:
    results: pd.DataFrame  # WRMSSE / WAPE par fold et modèle
    by_level: pd.DataFrame
    forecasts: dict  # {fold: {modèle: n x 28}}
    actuals: dict  # {fold: n x 28}
    infos: dict  # infos d'entraînement par fold
    final_model: DemandModel | None
    future_forecast: np.ndarray | None  # n x 28, après le dernier jour connu
    builder: FeatureBuilder


def run(sales, calendar, prices, cfg: TrainConfig | None = None, reference_baseline: str = "ma28_x_weekday",
        retrain_final: bool = True, log=print) -> RunResult:
    """Évalue LightGBM sur le dernier fold de validation et sur le test, puis entraîne le modèle final.

    - valid_3 : sert à choisir/calibrer (et à estimer l'incertitude pour les stocks)
    - test    : score final rapporté
    - final   : entraîné jusqu'au dernier jour connu, prévoit les 28 jours futurs
    """
    cfg = cfg or TrainConfig()
    n_days = len(data.day_columns(sales))
    folds = {f.name: f for f in make_folds(n_days)}
    eval_folds = [folds["valid_3"], folds["test"]]
    builder = make_builder(sales, calendar, prices, eval_folds[0].cutoff, n_days + HORIZON, cfg)

    results, levels, forecasts, actuals, infos = [], [], {}, {}, {}
    for fold in eval_folds:
        model, fc, info = train_fold(builder, fold.cutoff, cfg, log=log)
        ev, _, actual = fold_evaluator(sales, calendar, prices, fold.cutoff)
        fcs = {"lightgbm": fc, **baseline_forecasts(sales, fold.cutoff)}
        r, lv = score_forecasts(ev, actual, fcs, fold.name)
        results.append(r)
        levels.append(lv)
        forecasts[fold.name], actuals[fold.name], infos[fold.name] = fcs, actual, info
        log(r.sort_values("wrmsse")[["model", "wrmsse", "wape", "bias"]].round(3).to_string(index=False))
        del model

    final_model, future = None, None
    if retrain_final:
        rounds = max(50, int(infos["test"]["best_iteration"] * 1.05))
        final_model, future, info = train_fold(builder, n_days, cfg, early_stopping=False,
                                               num_boost_round=rounds, log=log)
        infos["final"] = info

    return RunResult(pd.concat(results, ignore_index=True), pd.concat(levels, ignore_index=True),
                     forecasts, actuals, infos, final_model, future, builder)


def summary_table(results: pd.DataFrame) -> pd.DataFrame:
    """Tableau comparatif : une ligne par modèle, colonnes valid / test."""
    t = results.pivot_table(index="model", columns="fold", values=["wrmsse", "wape", "bias"])
    t.columns = [f"{fold}_{metric}" for metric, fold in t.columns]
    cols = [c for c in ["valid_3_wrmsse", "test_wrmsse", "valid_3_wape", "test_wape", "test_bias"] if c in t]
    return t[cols].sort_values("test_wrmsse" if "test_wrmsse" in t else cols[0])


def export_artifacts(out_dir: Path, run_result: RunResult, sales: pd.DataFrame, calendar: pd.DataFrame,
                     prices: pd.DataFrame, cfg: TrainConfig, extra: dict | None = None,
                     reference_baseline: str = "ma28_x_weekday", history_days: int = 112) -> Path:
    """Écrit tout ce dont l'API, le dashboard et l'analyse des stocks ont besoin.

    artifacts/
      model/                 modèle final + métadonnées
      series.*               une ligne par série (identifiants, prix moyen)
      history.*              ventes des `history_days` derniers jours (format long)
      forecast_future.*      prévision des 28 jours suivant le dernier jour connu
      backtest.npz           réel / prévisions valid_3 et test (LightGBM + baseline de référence)
      metrics.json           scores, paramètres, infos d'entraînement
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    days = data.day_columns(sales)
    n_days = len(days)
    ids = sales[["id", "item_id", "dept_id", "cat_id", "store_id", "state_id"]].astype(str).reset_index(drop=True)
    dates = calendar.set_index("d_num")["date"]

    if run_result.final_model is not None:
        run_result.final_model.save(out / "model")

    # Prix moyen sur la fenêtre de test (valorisation des stocks)
    test_cut = make_folds(n_days)[-1].cutoff
    p_test = price_matrix(sales, calendar, prices, days[test_cut:test_cut + HORIZON])
    p_future = price_matrix(sales, calendar, prices, [f"d_{d}" for d in range(n_days + 1, n_days + HORIZON + 1)])
    series = ids.copy()
    with np.errstate(invalid="ignore"):
        series["avg_price"] = np.nan_to_num(np.nanmean(np.where(np.isnan(p_future), np.nan, p_future), axis=1))
    data.save_frame(series, out / "series")

    hist_days = list(range(n_days - history_days + 1, n_days + 1))
    hist = pd.DataFrame({
        "id": np.repeat(ids["id"].to_numpy(), history_days),
        "date": np.tile(dates.loc[hist_days].to_numpy(), len(ids)),
        "sales": sales[[f"d_{d}" for d in hist_days]].to_numpy(np.float32).reshape(-1),
    })
    data.save_frame(hist, out / "history")

    if run_result.future_forecast is not None:
        fut_days = list(range(n_days + 1, n_days + HORIZON + 1))
        fut = pd.DataFrame({
            "id": np.repeat(ids["id"].to_numpy(), HORIZON),
            "date": np.tile(dates.loc[fut_days].to_numpy(), len(ids)),
            "forecast": run_result.future_forecast.reshape(-1),
        })
        data.save_frame(fut, out / "forecast_future")

    fc = run_result.forecasts
    np.savez_compressed(
        out / "backtest.npz",
        valid_actual=run_result.actuals["valid_3"], test_actual=run_result.actuals["test"],
        valid_lightgbm=fc["valid_3"]["lightgbm"], test_lightgbm=fc["test"]["lightgbm"],
        valid_baseline=fc["valid_3"][reference_baseline], test_baseline=fc["test"][reference_baseline],
        test_price=np.nan_to_num(p_test),
    )

    metrics = {
        "reference_baseline": reference_baseline,
        "summary": summary_table(run_result.results).round(4).reset_index().to_dict(orient="records"),
        "results": run_result.results.round(4).to_dict(orient="records"),
        "by_level": run_result.by_level.round(4).to_dict(orient="records"),
        "train_infos": run_result.infos,
        "config": {k: v for k, v in asdict(cfg).items()},
        "n_series": len(sales),
        "last_known_date": str(dates.loc[n_days].date()),
        **(extra or {}),
    }
    (out / "metrics.json").write_text(json.dumps(metrics, indent=1, default=str, ensure_ascii=False))
    return out
