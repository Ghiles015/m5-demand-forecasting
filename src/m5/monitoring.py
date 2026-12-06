"""Suivi du drift : les données récentes ressemblent-elles à celles de l'entraînement ?

PSI (Population Stability Index), l'indicateur standard en banque et en retail :
    PSI = somme sur les tranches de (p_actuel - p_ref) x ln(p_actuel / p_ref)
Lecture usuelle : < 0.1 stable, 0.1–0.25 à surveiller, > 0.25 drift (ré-entraîner).

On suit aussi la performance au fil des semaines : si l'erreur se dégrade alors
que les features sont stables, c'est la relation demande/features qui a changé.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

WARNING, ALERT = 0.1, 0.25


def psi(reference: np.ndarray, current: np.ndarray, bins: int = 10, eps: float = 1e-4) -> float:
    ref = reference[~np.isnan(reference)]
    cur = current[~np.isnan(current)]
    if len(ref) == 0 or len(cur) == 0:
        return np.nan
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:  # variable quasi constante (ex. beaucoup de zéros) : tranches par valeur
        values = np.unique(np.concatenate([ref, cur]))
        p_ref = np.array([(ref == v).mean() for v in values])
        p_cur = np.array([(cur == v).mean() for v in values])
    else:
        edges[0], edges[-1] = -np.inf, np.inf
        p_ref = np.histogram(ref, edges)[0] / len(ref)
        p_cur = np.histogram(cur, edges)[0] / len(cur)
    p_ref, p_cur = np.clip(p_ref, eps, None), np.clip(p_cur, eps, None)
    return float(np.sum((p_cur - p_ref) * np.log(p_cur / p_ref)))


def status(value: float) -> str:
    if np.isnan(value):
        return "n/a"
    return "alerte" if value > ALERT else "à surveiller" if value > WARNING else "stable"


def drift_report(reference: pd.DataFrame, current: pd.DataFrame, columns: list[str],
                 sample: int = 200_000, seed: int = 0) -> pd.DataFrame:
    """PSI de chaque variable numérique entre une période de référence et la période courante."""
    ref = reference.sample(min(sample, len(reference)), random_state=seed)
    cur = current.sample(min(sample, len(current)), random_state=seed)
    rows = []
    for c in columns:
        if not pd.api.types.is_numeric_dtype(ref[c]):
            continue
        v = psi(ref[c].to_numpy(dtype=float), cur[c].to_numpy(dtype=float))
        rows.append({"feature": c, "psi": round(v, 4), "status": status(v),
                     "ref_mean": float(ref[c].mean()), "current_mean": float(cur[c].mean())})
    return pd.DataFrame(rows).sort_values("psi", ascending=False, ignore_index=True)


def weekly_performance(actual: np.ndarray, forecast: np.ndarray) -> pd.DataFrame:
    """WAPE et biais par semaine de l'horizon : l'erreur se dégrade-t-elle avec le temps ?"""
    rows = []
    for w in range(actual.shape[1] // 7):
        a, f = actual[:, w * 7:(w + 1) * 7], forecast[:, w * 7:(w + 1) * 7]
        rows.append({"week": w + 1, "wape": float(np.abs(f - a).sum() / a.sum()),
                     "bias": float((f - a).sum() / a.sum())})
    return pd.DataFrame(rows)
