"""Chargement des données M5 avec des types compacts.

Le fichier de ventes compte 30 490 séries x 1 941 jours. Chargé naïvement
(int64 / object), il dépasse plusieurs Go en mémoire ; avec des catégories
et des entiers 16 bits, il tient en quelques centaines de Mo.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from . import config

ID_COLS = ["id", "item_id", "dept_id", "cat_id", "store_id", "state_id"]
EVENT_COLS = ["event_name_1", "event_type_1", "event_name_2", "event_type_2"]
SNAP_COLS = ["snap_CA", "snap_TX", "snap_WI"]


def day_columns(df: pd.DataFrame) -> list[str]:
    """Colonnes d_1 ... d_N d'un tableau de ventes au format large."""
    return [c for c in df.columns if c.startswith("d_")]


def d_to_num(d: pd.Series) -> pd.Series:
    """'d_123' -> 123 (int16)."""
    return d.astype(str).str.slice(2).astype("int16")


def load_calendar(data_dir: Path | None = None) -> pd.DataFrame:
    data_dir = Path(data_dir or config.raw_data_dir())
    cal = pd.read_csv(data_dir / config.CALENDAR_FILE, parse_dates=["date"])
    cal["d_num"] = d_to_num(cal["d"])
    for c in EVENT_COLS + ["weekday"]:
        cal[c] = cal[c].astype("category")
    for c in SNAP_COLS:
        cal[c] = cal[c].astype("int8")
    for c in ["wday", "month"]:
        cal[c] = cal[c].astype("int8")
    cal["year"] = cal["year"].astype("int16")
    cal["wm_yr_wk"] = cal["wm_yr_wk"].astype("int32")
    return cal


def load_prices(data_dir: Path | None = None) -> pd.DataFrame:
    data_dir = Path(data_dir or config.raw_data_dir())
    return pd.read_csv(
        data_dir / config.PRICES_FILE,
        dtype={
            "store_id": "category",
            "item_id": "category",
            "wm_yr_wk": "int32",
            "sell_price": "float32",
        },
    )


def load_sales(data_dir: Path | None = None, filename: str | None = None) -> pd.DataFrame:
    """Ventes au format large (une ligne par série produit x magasin)."""
    data_dir = Path(data_dir or config.raw_data_dir())
    path = data_dir / (filename or config.SALES_FILE)
    header = pd.read_csv(path, nrows=0).columns
    dtypes = {c: "category" for c in ID_COLS}
    # Le maximum observé dans M5 est de l'ordre de quelques centaines : int16 suffit.
    dtypes.update({c: "int16" for c in header if c.startswith("d_")})
    return pd.read_csv(path, dtype=dtypes)


def to_long(
    sales: pd.DataFrame,
    calendar: pd.DataFrame,
    prices: pd.DataFrame,
    last_n_days: int | None = None,
    drop_pre_release: bool = True,
) -> pd.DataFrame:
    """Passe du format large au format long (une ligne par série x jour).

    - last_n_days : ne garde que les N derniers jours, pour limiter la mémoire.
    - drop_pre_release : supprime les jours où le produit n'avait pas encore de
      prix dans le magasin. Ces zéros ne sont pas une absence de demande mais
      une absence du produit en rayon ; les garder biaiserait le modèle vers 0.
    """
    days = day_columns(sales)
    if last_n_days is not None:
        days = days[-last_n_days:]

    long = sales[ID_COLS + days].melt(
        id_vars=ID_COLS, value_vars=days, var_name="d", value_name="sales"
    )
    long["sales"] = long["sales"].astype("int16")
    long["d_num"] = d_to_num(long["d"])
    long = long.drop(columns="d")

    cal_cols = ["d_num", "date", "wm_yr_wk", "wday", "month", "year"] + EVENT_COLS + SNAP_COLS
    long = long.merge(calendar[cal_cols], on="d_num", how="left")

    # On aligne les catégories avant la jointure, sinon pandas repasse en object.
    p = prices.copy()
    for c in ["store_id", "item_id"]:
        p[c] = pd.Categorical(p[c].astype(str), categories=long[c].cat.categories)
    long = long.merge(p, on=["store_id", "item_id", "wm_yr_wk"], how="left")

    if drop_pre_release:
        long = long[long["sell_price"].notna()]

    # SNAP pertinent = celui de l'état du magasin
    state = long["state_id"].astype(str)
    long["snap"] = np.select(
        [state == "CA", state == "TX", state == "WI"],
        [long["snap_CA"], long["snap_TX"], long["snap_WI"]],
        default=0,
    ).astype("int8")
    long = long.drop(columns=SNAP_COLS)

    return long.sort_values(["id", "d_num"]).reset_index(drop=True)


def save_frame(df: pd.DataFrame, path: Path) -> Path:
    """Parquet si pyarrow est installé (cas de Kaggle), pickle sinon."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        import pyarrow  # noqa: F401

        out = path.with_suffix(".parquet")
        df.to_parquet(out, index=False)
    except ImportError:
        out = path.with_suffix(".pkl")
        df.to_pickle(out)
    return out


def load_frame(path: Path) -> pd.DataFrame:
    path = Path(path)
    for suffix, reader in ((".parquet", pd.read_parquet), (".pkl", pd.read_pickle)):
        p = path.with_suffix(suffix)
        if p.exists():
            return reader(p)
    raise FileNotFoundError(f"Ni {path.with_suffix('.parquet')} ni {path.with_suffix('.pkl')}")
