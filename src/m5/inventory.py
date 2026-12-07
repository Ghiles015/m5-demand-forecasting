"""De la prévision au stock : combien faut-il mettre en rayon ?

Politique simulée (simple et courante en distribution) : réapprovisionnement
hebdomadaire. Au début de chaque semaine, on monte le stock à un niveau cible :

    cible = prévision de la semaine + z x sigma

- z fixe le taux de service visé (z = 1.64 ≈ 95 % de chances de ne pas rompre).
- sigma = incertitude de la prévision, calibrée sur la période de validation.
  On suppose une variance de l'erreur proportionnelle à la prévision (comme
  pour une loi de Poisson), avec un coefficient k propre à chaque
  magasin x département : sigma = sqrt(k x prévision).

On compare ensuite, sur la fenêtre de test, deux prévisions (LightGBM vs
baseline) : pour un même taux de service, combien de stock faut-il ?
Une meilleure prévision = moins d'incertitude = moins de stock de sécurité.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm

WEEK = 7


def weekly(M: np.ndarray) -> np.ndarray:
    """(n x 28) -> (n x 4) en sommant par semaine."""
    n, h = M.shape
    return M[:, : h // WEEK * WEEK].reshape(n, h // WEEK, WEEK).sum(axis=2)


def calibrate_k(actual: np.ndarray, forecast: np.ndarray, groups: np.ndarray, min_fc: float = 0.5) -> np.ndarray:
    """Coefficient k par groupe : somme(erreur²) / somme(prévision), sur les semaines de validation.

    Renvoie k pour chaque série (celui de son groupe).
    """
    a, f = weekly(actual), weekly(forecast)
    err2 = ((a - f) ** 2).sum(axis=1)
    fc = np.maximum(f, min_fc).sum(axis=1)
    df = pd.DataFrame({"g": groups, "err2": err2, "fc": fc}).groupby("g")[["err2", "fc"]].sum()
    k_group = (df["err2"] / df["fc"]).clip(lower=0.1)
    return pd.Series(groups).map(k_group).fillna(k_group.median()).to_numpy()


def safety_stock(forecast_week: np.ndarray, k: np.ndarray, service_level: float) -> np.ndarray:
    z = norm.ppf(service_level)
    return z * np.sqrt(k * np.maximum(forecast_week, 0.5))


def simulate(actual: np.ndarray, forecast: np.ndarray, k: np.ndarray, service_level: float,
             price: np.ndarray | None = None) -> dict:
    """Simule 4 semaines de réapprovisionnement ; ventes perdues en cas de rupture.

    Renvoie les indicateurs agrégés sur toutes les séries x semaines.
    """
    a, f = weekly(actual), weekly(forecast)
    # Un stock ne peut pas être négatif (z < 0 quand le niveau de service visé est < 50 %)
    target = np.maximum(np.ceil(f + safety_stock(f, k[:, None], service_level)), 0)
    sold = np.minimum(a, target)
    lost = a - sold
    leftover = target - sold
    p = np.ones(a.shape[0]) if price is None else np.where(price > 0, price, np.nan)
    pw = np.nan_to_num(p)[:, None]
    demand = a.sum()
    return {
        "service_level_target": service_level,
        "fill_rate": float(sold.sum() / demand) if demand else np.nan,  # part de la demande servie
        "stockout_rate": float((lost > 0).mean()),  # part des séries x semaines en rupture
        "avg_stock_units": float(target.mean()),
        "leftover_units": float(leftover.sum()),
        "lost_units": float(lost.sum()),
        "leftover_value": float((leftover * pw).sum()),
        "lost_sales_value": float((lost * pw).sum()),
        "stock_value": float((target * pw).sum()),
    }


def frontier(actual: np.ndarray, forecasts: dict[str, np.ndarray], ks: dict[str, np.ndarray],
             price: np.ndarray | None = None, levels=None) -> pd.DataFrame:
    """Taux de service obtenu vs stock nécessaire, pour plusieurs niveaux de service visés."""
    levels = levels if levels is not None else [0.5, 0.6, 0.7, 0.75, 0.8, 0.85, 0.9, 0.925, 0.95, 0.975, 0.99]
    rows = [{"model": name, **simulate(actual, fc, ks[name], sl, price)}
            for name, fc in forecasts.items() for sl in levels]
    return pd.DataFrame(rows)


def stock_needed_at(front: pd.DataFrame, fill_rate: float, value_col: str = "stock_value") -> pd.Series:
    """Stock nécessaire (interpolé) pour atteindre un taux de service donné, par modèle."""
    out = {}
    for model, g in front.groupby("model"):
        g = g.sort_values("fill_rate")
        inside = g["fill_rate"].min() <= fill_rate <= g["fill_rate"].max()
        out[model] = float(np.interp(fill_rate, g["fill_rate"], g[value_col])) if inside else np.nan
    return pd.Series(out, name=f"{value_col}@{fill_rate:.0%}")


def recommend(forecast_next_days: np.ndarray, k: float, service_level: float = 0.95,
              on_hand: float = 0.0) -> dict:
    """Recommandation pour une série : niveau cible de la semaine et quantité à commander."""
    fw = float(np.sum(forecast_next_days[:WEEK]))
    ss = float(safety_stock(np.array([fw]), np.array([k]), service_level)[0])
    target = float(np.ceil(fw + ss))
    return {"forecast_week": round(fw, 2), "safety_stock": round(ss, 2), "target_stock": target,
            "order_quantity": max(0.0, target - on_hand), "service_level": service_level}
