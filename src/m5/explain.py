"""Explicabilité avec les valeurs SHAP.

LightGBM calcule les valeurs SHAP exactes (algorithme TreeSHAP) via
predict(..., pred_contrib=True) : pas besoin de la librairie shap.
Avec la perte Tweedie, les contributions s'additionnent sur l'échelle log :
    prévision = exp(base + somme des contributions)
Une contribution de +0.1 multiplie donc la prévision par exp(0.1) ≈ 1.105.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .model import DemandModel

FEATURE_GROUPS = {
    "historique de ventes": ("lag_", "rmean_", "rstd_", "same_wday", "zero_share", "trend_"),
    "prix": ("sell_price", "price_", "days_since_release"),
    "calendrier": ("wday", "month", "mday", "week", "event_"),
    "SNAP": ("snap",),
    "identifiants": ("item_id", "dept_id", "cat_id", "store_id", "state_id"),
}


def feature_group(name: str) -> str:
    for group, prefixes in FEATURE_GROUPS.items():
        if name.startswith(prefixes):
            return group
    return "autre"


def shap_values(model: DemandModel, X: pd.DataFrame) -> pd.DataFrame | None:
    return model.contributions(X)


def shap_importance(contrib: pd.DataFrame) -> pd.DataFrame:
    """Importance globale = moyenne des |SHAP| par variable (et par groupe de variables)."""
    c = contrib.drop(columns="base_value").abs().mean().sort_values(ascending=False)
    df = c.rename("mean_abs_shap").reset_index().rename(columns={"index": "feature"})
    df["group"] = df["feature"].map(feature_group)
    df["share"] = df["mean_abs_shap"] / df["mean_abs_shap"].sum()
    return df


def explain_row(contrib: pd.DataFrame, X: pd.DataFrame, idx, top: int = 8) -> pd.DataFrame:
    """Les variables qui pèsent le plus sur une prévision précise, en effet multiplicatif."""
    row = contrib.loc[idx].drop("base_value")
    top_feats = row.abs().sort_values(ascending=False).head(top).index
    return pd.DataFrame({
        "feature": top_feats,
        "valeur": [X.loc[idx, f] for f in top_feats],
        "shap": row[top_feats].to_numpy(),
        "effet": [f"x{np.exp(v):.2f}" for v in row[top_feats]],
    })
