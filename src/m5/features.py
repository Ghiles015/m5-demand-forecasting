"""Construction des features pour le modèle global (une ligne = série x jour).

Choix clé : toutes les features de demande utilisent des données décalées d'au
moins 28 jours (= l'horizon). Un seul modèle prévoit donc les 28 jours d'un
coup, sans prévision récursive (pas d'erreurs qui s'accumulent) et sans fuite
d'information : pour prévoir le jour t, on n'utilise que les ventes jusqu'à t-28.

Les calculs se font sur des matrices (séries x jours) avec numpy, beaucoup plus
rapide qu'un groupby/rolling pandas sur 20 millions de lignes.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .data import day_columns

MIN_LAG = 28
LAGS = [28, 35, 42, 49, 56]
ROLL_WINDOWS = [7, 14, 28, 56, 112]
ID_FEATURES = ["item_id", "dept_id", "cat_id", "store_id", "state_id"]
CAT_FEATURES = ID_FEATURES + ["event_name_1", "event_type_1"]
MAX_LOOKBACK = MIN_LAG + max(max(LAGS) - MIN_LAG, max(ROLL_WINDOWS))  # 140 jours


def sales_matrix(sales: pd.DataFrame, n_days_total: int) -> np.ndarray:
    """Ventes (n_series x n_days_total), NaN au-delà des jours connus (futur)."""
    known = sales[day_columns(sales)].to_numpy(dtype=np.float32)
    Y = np.full((known.shape[0], n_days_total), np.nan, dtype=np.float32)
    k = min(known.shape[1], n_days_total)
    Y[:, :k] = known[:, :k]
    return Y


def _shift(M: np.ndarray, k: int) -> np.ndarray:
    out = np.full_like(M, np.nan)
    out[:, k:] = M[:, :-k]
    return out


def _rolling_mean_std(M: np.ndarray, w: int) -> tuple[np.ndarray, np.ndarray]:
    """Moyenne et écart-type glissants sur w jours (fenêtre se terminant au jour t)."""
    X = np.nan_to_num(M, nan=0.0).astype(np.float64)
    c1 = np.concatenate([np.zeros((X.shape[0], 1)), np.cumsum(X, axis=1)], axis=1)
    c2 = np.concatenate([np.zeros((X.shape[0], 1)), np.cumsum(X * X, axis=1)], axis=1)
    s1 = c1[:, w:] - c1[:, :-w]
    s2 = c2[:, w:] - c2[:, :-w]
    mean = np.full(M.shape, np.nan)
    std = np.full(M.shape, np.nan)
    mean[:, w - 1:] = s1 / w
    std[:, w - 1:] = np.sqrt(np.maximum(s2 / w - (s1 / w) ** 2, 0))
    return mean.astype(np.float32), std.astype(np.float32)


def demand_features(Y: np.ndarray) -> dict[str, np.ndarray]:
    """Features de demande, toutes calculées à partir de Y décalé de >= 28 jours."""
    feats = {}
    for L in LAGS:
        feats[f"lag_{L}"] = _shift(Y, L)
    base = _shift(Y, MIN_LAG)
    for w in ROLL_WINDOWS:
        m, s = _rolling_mean_std(base, w)
        # les w premiers jours après le décalage sont incomplets
        m[:, : MIN_LAG + w - 1] = np.nan
        s[:, : MIN_LAG + w - 1] = np.nan
        feats[f"rmean_{w}"] = m
        if w in (7, 28, 112):
            feats[f"rstd_{w}"] = s
    # même jour de semaine, 4 dernières semaines connues
    feats["same_wday_mean_4w"] = np.mean([feats[f"lag_{L}"] for L in (28, 35, 42, 49)], axis=0)
    # part de jours à zéro sur 28 jours (intermittence récente)
    zero = (np.nan_to_num(base, nan=1.0) == 0).astype(np.float32)
    zm, _ = _rolling_mean_std(zero, 28)
    feats["zero_share_28"] = zm
    feats["trend_28_112"] = feats["rmean_28"] / (feats["rmean_112"] + 0.1)
    return feats


def price_features(P: np.ndarray) -> dict[str, np.ndarray]:
    """Features de prix. P = prix (n_series x jours), NaN quand le produit n'est pas en vente."""
    with np.errstate(invalid="ignore", divide="ignore"):
        mean_p = np.nanmean(np.where(np.isnan(P), np.nan, P), axis=1, keepdims=True)
        max_p = np.nanmax(np.where(np.isnan(P), -np.inf, P), axis=1, keepdims=True)
        feats = {
            "sell_price": P,
            "price_rel_mean": P / mean_p,  # < 1 : prix plus bas que d'habitude
            "price_rel_max": P / max_p,  # < 1 : probable promotion
            "price_change_7": P / _shift(P, 7) - 1,
        }
    released = ~np.isnan(P)
    first = np.where(released.any(axis=1), released.argmax(axis=1), P.shape[1])
    feats["days_since_release"] = (np.arange(P.shape[1])[None, :] - first[:, None]).astype(np.float32)
    return feats


def calendar_features(calendar: pd.DataFrame, n_days_total: int) -> pd.DataFrame:
    cal = calendar.sort_values("d_num").iloc[:n_days_total].reset_index(drop=True)
    out = pd.DataFrame({
        "d_num": cal["d_num"].astype("int16"),
        "date": cal["date"],
        "wday": cal["wday"].astype("int8"),
        "month": cal["month"].astype("int8"),
        "mday": cal["date"].dt.day.astype("int8"),
        "week": cal["date"].dt.isocalendar().week.astype("int8").to_numpy(),
        "event_name_1": cal["event_name_1"],
        "event_type_1": cal["event_type_1"],
        "is_christmas": ((cal["date"].dt.month == 12) & (cal["date"].dt.day == 25)).astype("int8"),
    })
    for st in ("CA", "TX", "WI"):
        out[f"snap_{st}"] = cal[f"snap_{st}"].astype("int8")
    return out


class FeatureBuilder:
    """Prépare les matrices sur une plage de jours, puis produit le tableau long voulu.

    first_day / last_day : indices M5 (base 1). last_day peut dépasser les jours
    connus (jusqu'à +28) pour prévoir le futur : prix et calendrier sont connus
    à l'avance dans M5, les ventes futures valent NaN.
    Mémoire : ~25 matrices float32 de n_series x (last_day - first_day + 1).
    """

    def __init__(self, sales: pd.DataFrame, calendar: pd.DataFrame, prices: pd.DataFrame,
                 first_day: int, last_day: int):
        from .backtest import price_matrix  # import local pour éviter un cycle

        n_known = len(day_columns(sales))
        if last_day > n_known + MIN_LAG:
            raise ValueError(f"last_day={last_day} : au plus {MIN_LAG} jours après le dernier jour connu ({n_known})")
        self.first_day, self.last_day = first_day, last_day
        self.ids = sales[["id"] + ID_FEATURES].reset_index(drop=True)
        self.n_series = len(sales)
        width = last_day - first_day + 1

        known_cols = [f"d_{d}" for d in range(first_day, min(last_day, n_known) + 1)]
        self.Y = np.full((self.n_series, width), np.nan, dtype=np.float32)
        self.Y[:, : len(known_cols)] = sales[known_cols].to_numpy(dtype=np.float32)

        days = [f"d_{d}" for d in range(first_day, last_day + 1)]
        self.P = price_matrix(sales, calendar, prices, days)
        self.demand = demand_features(self.Y)
        self.price = price_features(self.P)
        cal = calendar.set_index("d_num").loc[range(first_day, last_day + 1)].reset_index()
        self.cal = calendar_features(cal, width)
        self.state = self.ids["state_id"].astype(str).to_numpy()

    def frame(self, day_from: int, day_to: int) -> pd.DataFrame:
        """Tableau long pour les jours d_{day_from} à d_{day_to} inclus.

        Les features de demande ne sont complètes qu'à partir de first_day + MAX_LOOKBACK.
        """
        if day_from < self.first_day or day_to > self.last_day:
            raise ValueError("plage hors de la fenêtre préparée")
        a, b = day_from - self.first_day, day_to - self.first_day + 1
        n_days = b - a
        n = self.n_series

        def flat(M):
            return M[:, a:b].reshape(-1)

        df = pd.DataFrame({c: pd.Categorical(np.repeat(self.ids[c].astype(str).to_numpy(), n_days),
                                             categories=self.ids[c].astype("category").cat.categories)
                           for c in ["id"] + ID_FEATURES})
        cal = self.cal.iloc[a:b]
        for c in ["d_num", "date", "wday", "month", "mday", "week", "is_christmas"]:
            df[c] = np.tile(cal[c].to_numpy(), n)
        for c in ["event_name_1", "event_type_1"]:
            df[c] = pd.Categorical(np.tile(cal[c].astype(object).to_numpy(), n),
                                   categories=self.cal[c].cat.categories)
        snap = np.zeros((n, n_days), dtype=np.int8)
        for st in ("CA", "TX", "WI"):
            snap[self.state == st] = cal[f"snap_{st}"].to_numpy()
        df["snap"] = snap.reshape(-1)
        for name, M in {**self.demand, **self.price}.items():
            df[name] = flat(M)
        df["sales"] = flat(self.Y)
        df["released"] = ~np.isnan(flat(self.P))
        return df


def feature_columns() -> list[str]:
    demand = [f"lag_{L}" for L in LAGS] + [f"rmean_{w}" for w in ROLL_WINDOWS] + \
             ["rstd_7", "rstd_28", "rstd_112", "same_wday_mean_4w", "zero_share_28", "trend_28_112"]
    price = ["sell_price", "price_rel_mean", "price_rel_max", "price_change_7", "days_since_release"]
    cal = ["wday", "month", "mday", "week", "snap", "event_name_1", "event_type_1"]
    return ID_FEATURES + cal + demand + price
