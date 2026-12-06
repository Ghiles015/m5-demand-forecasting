"""Fonctions d'analyse utilisées dans le notebook d'exploration."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .data import day_columns


def first_sale_index(values: np.ndarray) -> np.ndarray:
    """Indice du premier jour avec une vente > 0 pour chaque ligne (-1 si jamais)."""
    has_sale = values > 0
    idx = has_sale.argmax(axis=1)
    idx[~has_sale.any(axis=1)] = -1
    return idx


def demand_profile(sales: pd.DataFrame, last_n_days: int = 365) -> pd.DataFrame:
    """Classe chaque série selon Syntetos-Boylan (ADI / CV²).

    - ADI : intervalle moyen entre deux ventes non nulles (1 = vend tous les jours)
    - CV² : variabilité des quantités quand il y a une vente
    Seuils classiques : ADI = 1.32, CV² = 0.49
      smooth (régulier), erratic, intermittent, lumpy (le plus dur à prévoir).
    Calcul sur les derniers jours, après la première vente, pour ignorer
    la période où le produit n'était pas encore référencé.
    """
    days = day_columns(sales)[-last_n_days:]
    values = sales[days].to_numpy(dtype=np.float32)
    start = first_sale_index(values)

    rows = []
    for v, s in zip(values, start):
        if s < 0:
            rows.append((np.nan, np.nan, 1.0, "no_sales"))
            continue
        v = v[s:]
        nz = v[v > 0]
        adi = len(v) / len(nz)
        cv2 = (nz.std() / nz.mean()) ** 2 if len(nz) > 1 else 0.0
        zero_share = float((v == 0).mean())
        if adi < 1.32:
            cls = "smooth" if cv2 < 0.49 else "erratic"
        else:
            cls = "intermittent" if cv2 < 0.49 else "lumpy"
        rows.append((adi, cv2, zero_share, cls))

    out = pd.DataFrame(rows, columns=["adi", "cv2", "zero_share", "profile"], index=sales.index)
    return pd.concat([sales[["id", "cat_id", "store_id"]], out], axis=1)


def daily_totals(sales: pd.DataFrame, calendar: pd.DataFrame, by: str | None = None) -> pd.DataFrame:
    """Ventes totales par jour (option : par niveau de hiérarchie), indexées par date."""
    days = day_columns(sales)
    if by is None:
        totals = sales[days].sum(axis=0).to_frame("sales")
    else:
        totals = sales.groupby(by, observed=True)[days].sum().T
    dates = calendar.set_index("d")["date"]
    totals.index = pd.DatetimeIndex(dates.loc[totals.index].values, name="date")
    return totals
