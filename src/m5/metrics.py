"""WRMSSE : la métrique officielle de M5.

Principe :
- On agrège les 30 490 séries sur les 12 niveaux de la hiérarchie
  (total, état, magasin, catégorie, département, croisements, produit...),
  soit 42 840 séries au total.
- Pour chaque série agrégée, RMSSE = RMSE de la prévision divisée par l'erreur
  d'une prévision naïve (y_t = y_{t-1}) sur l'historique. Une RMSSE < 1 bat
  donc le naïf « en moyenne historique ».
- Chaque série est pondérée par son chiffre d'affaires sur les 28 derniers
  jours d'entraînement ; chaque niveau pèse 1/12.

Une WRMSSE plus basse est meilleure. Le gagnant de M5 obtenait ~0.52 sur le test.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import sparse

LEVELS: list[tuple[str, list[str]]] = [
    ("1_total", []),
    ("2_state", ["state_id"]),
    ("3_store", ["store_id"]),
    ("4_cat", ["cat_id"]),
    ("5_dept", ["dept_id"]),
    ("6_state_cat", ["state_id", "cat_id"]),
    ("7_state_dept", ["state_id", "dept_id"]),
    ("8_store_cat", ["store_id", "cat_id"]),
    ("9_store_dept", ["store_id", "dept_id"]),
    ("10_item", ["item_id"]),
    ("11_item_state", ["item_id", "state_id"]),
    ("12_item_store", ["item_id", "store_id"]),
]


def build_aggregation_matrix(ids: pd.DataFrame) -> tuple[sparse.csr_matrix, pd.DataFrame]:
    """Matrice S (n_agg x n_series) telle que S @ Y donne les séries agrégées.

    ids : colonnes item_id, dept_id, cat_id, store_id, state_id (une ligne par série).
    Renvoie aussi un tableau décrivant chaque ligne de S (niveau, clé).
    """
    n = len(ids)
    blocks, meta = [], []
    for level, cols in LEVELS:
        if cols:
            key = ids[cols].astype(str).agg("__".join, axis=1)
        else:
            key = pd.Series("total", index=ids.index)
        codes, uniques = pd.factorize(key, sort=True)
        blocks.append(sparse.csr_matrix(
            (np.ones(n, dtype=np.float32), (codes, np.arange(n))), shape=(len(uniques), n)
        ))
        meta.append(pd.DataFrame({"level": level, "key": uniques}))
    return sparse.vstack(blocks).tocsr(), pd.concat(meta, ignore_index=True)


def _naive_scale(train: np.ndarray) -> np.ndarray:
    """Moyenne des (y_t - y_{t-1})² à partir de la première vente non nulle."""
    started = np.cumsum(train > 0, axis=1) > 0
    diff2 = np.diff(train, axis=1) ** 2
    mask = started[:, 1:]
    count = mask.sum(axis=1)
    scale = (diff2 * mask).sum(axis=1) / np.maximum(count, 1)
    # Séries sans variation : on évite la division par zéro.
    return np.where(scale > 0, scale, np.nan)


@dataclass
class WRMSSEEvaluator:
    """Prépare échelles et poids une fois, puis évalue n'importe quelle prévision.

    train  : ventes (n_series x T_train), en unités
    revenue_last28 : chiffre d'affaires par série sur les 28 derniers jours d'entraînement
    """

    S: sparse.csr_matrix
    meta: pd.DataFrame
    scale: np.ndarray
    weight: np.ndarray

    @classmethod
    def from_train(cls, ids: pd.DataFrame, train: np.ndarray, revenue_last28: np.ndarray):
        S, meta = build_aggregation_matrix(ids)
        agg_train = np.asarray(S @ train.astype(np.float64))
        scale = _naive_scale(agg_train)
        agg_rev = np.asarray(S @ revenue_last28.astype(np.float64)).ravel()
        weight = np.zeros_like(agg_rev)
        for level in meta["level"].unique():
            m = (meta["level"] == level).to_numpy()
            weight[m] = agg_rev[m] / agg_rev[m].sum() / len(LEVELS)
        return cls(S=S, meta=meta, scale=scale, weight=weight)

    def rmsse(self, actual: np.ndarray, forecast: np.ndarray) -> np.ndarray:
        agg_a = np.asarray(self.S @ actual.astype(np.float64))
        agg_f = np.asarray(self.S @ forecast.astype(np.float64))
        mse = ((agg_a - agg_f) ** 2).mean(axis=1)
        return np.sqrt(mse / self.scale)

    def score(self, actual: np.ndarray, forecast: np.ndarray) -> float:
        r = self.rmsse(actual, forecast)
        ok = ~np.isnan(r)
        return float(np.sum(self.weight[ok] * r[ok]))

    def score_by_level(self, actual: np.ndarray, forecast: np.ndarray) -> pd.Series:
        r = self.rmsse(actual, forecast)
        contrib = pd.Series(np.nan_to_num(self.weight * r), index=self.meta["level"])
        # contribution de chaque niveau, ramenée à l'échelle d'une WRMSSE (x12)
        return contrib.groupby(level=0, sort=False).sum() * len(LEVELS)


def revenue_last_28(sales_train: np.ndarray, price_matrix_last28: np.ndarray) -> np.ndarray:
    """Chiffre d'affaires par série sur les 28 derniers jours (prix manquant = 0)."""
    return (sales_train[:, -28:] * np.nan_to_num(price_matrix_last28)).sum(axis=1)


def bottom_level_errors(actual: np.ndarray, forecast: np.ndarray) -> dict[str, float]:
    """Erreurs simples au niveau produit x magasin, plus parlantes pour un métier."""
    err = forecast - actual
    total = actual.sum()
    return {
        "rmse": float(np.sqrt((err ** 2).mean())),
        "mae": float(np.abs(err).mean()),
        # WAPE : erreur absolue totale / volume total, robuste aux zéros (contrairement au MAPE)
        "wape": float(np.abs(err).sum() / total) if total > 0 else float("nan"),
        "bias": float(err.sum() / total) if total > 0 else float("nan"),
    }
