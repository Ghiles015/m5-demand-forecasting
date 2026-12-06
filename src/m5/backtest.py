"""Backtesting temporel (rolling origin).

On ne fait JAMAIS de split aléatoire sur une série temporelle : ce serait
entraîner sur le futur pour prédire le passé. On simule plutôt la réalité :
à une date de coupure, on n'utilise que le passé et on prévoit les 28 jours suivants.

Découpage retenu (indices de jours M5, 1941 jours au total) :
- test       : d_1914 à d_1941 (les 28 derniers jours), jamais utilisé pour choisir un modèle
- validation : 3 fenêtres de 28 jours juste avant (fins en d_1857, d_1885, d_1913)
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd

from .data import day_columns
from .metrics import WRMSSEEvaluator, bottom_level_errors, revenue_last_28

HORIZON = 28
ID_COLS = ["item_id", "dept_id", "cat_id", "store_id", "state_id"]


@dataclass(frozen=True)
class Fold:
    name: str
    cutoff: int  # nombre de jours d'entraînement (le dernier jour connu est d_cutoff)

    @property
    def window(self) -> tuple[int, int]:
        return self.cutoff + 1, self.cutoff + HORIZON


def make_folds(n_days: int, n_valid: int = 3, horizon: int = HORIZON) -> list[Fold]:
    test_cutoff = n_days - horizon
    folds = [Fold(f"valid_{i + 1}", test_cutoff - (n_valid - i) * horizon) for i in range(n_valid)]
    return folds + [Fold("test", test_cutoff)]


def price_matrix(sales: pd.DataFrame, calendar: pd.DataFrame, prices: pd.DataFrame, days: list[str]) -> np.ndarray:
    """Prix (n_series x len(days)), NaN si le produit n'est pas vendu ce jour-là."""
    week_of_day = calendar.set_index("d").loc[days, "wm_yr_wk"].to_numpy()
    weeks = np.unique(week_of_day)
    p = prices[prices["wm_yr_wk"].isin(weeks)]
    wide = p.pivot_table(index=["store_id", "item_id"], columns="wm_yr_wk", values="sell_price", observed=True)
    key = pd.MultiIndex.from_arrays([sales["store_id"].astype(str), sales["item_id"].astype(str)])
    wide.index = pd.MultiIndex.from_arrays([wide.index.get_level_values(0).astype(str),
                                            wide.index.get_level_values(1).astype(str)])
    wide = wide.reindex(key).reindex(columns=weeks)
    col_pos = np.searchsorted(weeks, week_of_day)
    return wide.to_numpy(dtype=np.float32)[:, col_pos]


def fold_evaluator(sales: pd.DataFrame, calendar: pd.DataFrame, prices: pd.DataFrame,
                   cutoff: int) -> tuple[WRMSSEEvaluator, np.ndarray, np.ndarray]:
    """Prépare l'évaluateur WRMSSE d'un fold et renvoie (évaluateur, train, réel)."""
    days = day_columns(sales)
    Y = sales[days].to_numpy(dtype=np.float32)
    train, actual = Y[:, :cutoff], Y[:, cutoff : cutoff + HORIZON]
    prices_28 = price_matrix(sales, calendar, prices, days[cutoff - 28 : cutoff])
    ev = WRMSSEEvaluator.from_train(sales[ID_COLS], train, revenue_last_28(train, prices_28))
    return ev, train, actual


def score_forecasts(ev: WRMSSEEvaluator, actual: np.ndarray, forecasts: dict[str, np.ndarray],
                    fold_name: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows, level_rows = [], []
    for name, fc in forecasts.items():
        rows.append({"fold": fold_name, "model": name, "wrmsse": ev.score(actual, fc),
                     **bottom_level_errors(actual, fc)})
        lv = ev.score_by_level(actual, fc)
        level_rows.append(pd.DataFrame({"fold": fold_name, "model": name,
                                        "level": lv.index, "wrmsse": lv.values}))
    return pd.DataFrame(rows), pd.concat(level_rows, ignore_index=True)


def run_backtest(
    sales: pd.DataFrame,
    calendar: pd.DataFrame,
    prices: pd.DataFrame,
    models: dict[str, Callable[[np.ndarray, int], np.ndarray]],
    folds: list[Fold] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Évalue chaque modèle sur chaque fold.

    Renvoie :
    - results : une ligne par (fold, modèle) avec WRMSSE et erreurs au niveau produit x magasin
    - by_level : WRMSSE décomposée par niveau de hiérarchie
    - forecasts : {fold: {modèle: prévisions}} pour les graphiques
    """
    folds = folds or make_folds(len(day_columns(sales)))
    all_rows, all_levels, forecasts = [], [], {}
    for fold in folds:
        ev, train, actual = fold_evaluator(sales, calendar, prices, fold.cutoff)
        forecasts[fold.name] = {name: np.clip(model(train, HORIZON), 0, None) for name, model in models.items()}
        rows, levels = score_forecasts(ev, actual, forecasts[fold.name], fold.name)
        all_rows.append(rows)
        all_levels.append(levels)
    return pd.concat(all_rows, ignore_index=True), pd.concat(all_levels, ignore_index=True), forecasts


def summarize(results: pd.DataFrame) -> pd.DataFrame:
    """Moyenne sur les folds de validation + score sur le test, triés par validation."""
    valid = results[results["fold"].str.startswith("valid")]
    agg = valid.groupby("model")[["wrmsse", "rmse", "mae", "wape", "bias"]].mean().add_prefix("valid_")
    agg["valid_wrmsse_std"] = valid.groupby("model")["wrmsse"].std()
    test = results[results["fold"] == "test"].set_index("model")[["wrmsse", "wape"]].add_prefix("test_")
    return agg.join(test).sort_values("valid_wrmsse")
