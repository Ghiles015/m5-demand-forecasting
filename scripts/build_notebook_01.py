"""Construit notebooks/01_exploration.ipynb à partir des cellules ci-dessous.

Garder la source du notebook dans un script rend les diffs Git lisibles.
"""
import json
from pathlib import Path

CELLS = [
("md", """# 01 — Exploration des données M5

**Objectif** : comprendre la structure de la demande (hiérarchie, saisonnalités, intermittence,
effets des événements, du SNAP et des prix) avant de modéliser, puis préparer un jeu de
données au format long pour les étapes suivantes.

Données : [M5 Forecasting - Accuracy](https://www.kaggle.com/competitions/m5-forecasting-accuracy/data)
(Walmart, 30 490 séries produit × magasin, 1 941 jours)."""),

("code", """import subprocess
import sys
from pathlib import Path

# Sur Kaggle : clone du repo pour importer le package m5 (activer Internet dans les paramètres du notebook)
REPO_URL = "https://github.com/Ghiles015/m5-demand-forecasting.git"
ON_KAGGLE = Path("/kaggle/input").exists()

if ON_KAGGLE:
    repo = Path("/kaggle/working/m5-demand-forecasting")
    if not repo.exists():
        subprocess.run(["git", "clone", "--depth", "1", REPO_URL, str(repo)], check=True)
    sys.path.insert(0, str(repo / "src"))
else:
    sys.path.insert(0, str(Path.cwd().parent / "src"))"""),

("code", """import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from m5 import config, data, eda

config.ensure_dirs()
plt.rcParams.update({"figure.figsize": (12, 4), "axes.spines.top": False, "axes.spines.right": False})
SUMMARY = {}

def savefig(name):
    plt.tight_layout()
    plt.savefig(config.FIG_DIR / f"{name}.png", dpi=120)
    plt.show()

print("Données lues depuis :", config.raw_data_dir())"""),

("code", """calendar = data.load_calendar()
prices = data.load_prices()
sales = data.load_sales()
DAYS = data.day_columns(sales)

mem = lambda df: df.memory_usage(deep=True).sum() / 1e6
print(f"sales    : {sales.shape}  {mem(sales):.0f} Mo")
print(f"calendar : {calendar.shape}  {mem(calendar):.1f} Mo")
print(f"prices   : {prices.shape}  {mem(prices):.0f} Mo")
sales.iloc[:3, :10]"""),

("md", """## 1. Hiérarchie

M5 est une série **hiérarchique** : produit → département → catégorie, et magasin → état.
La métrique officielle (WRMSSE) évalue les 12 niveaux d'agrégation."""),

("code", """hier = {c: int(sales[c].nunique()) for c in ["item_id", "dept_id", "cat_id", "store_id", "state_id"]}
hier["series"] = len(sales)
hier["days"] = len(DAYS)
SUMMARY["hierarchy"] = hier
SUMMARY["period"] = [str(calendar["date"].min().date()), str(calendar.loc[calendar["d"] == DAYS[-1], "date"].iloc[0].date())]
print(hier, SUMMARY["period"])
sales.groupby(["cat_id", "dept_id"], observed=True).size().rename("n_series").to_frame()"""),

("md", "## 2. Ventes totales dans le temps"),

("code", """total = eda.daily_totals(sales, calendar)
ax = total["sales"].plot(alpha=0.35, label="journalier")
total["sales"].rolling(28).mean().plot(ax=ax, lw=2, label="moyenne mobile 28 j")
ax.set(title="Ventes totales Walmart (M5)", xlabel="", ylabel="unités / jour")
ax.legend()
savefig("01_total_sales")

yearly = total["sales"].groupby(total.index.year).mean()
SUMMARY["mean_daily_sales_by_year"] = {int(k): round(float(v)) for k, v in yearly.items()}
yearly.round(0)"""),

("code", """fig, axes = plt.subplots(1, 2, figsize=(14, 4))
for by, ax in zip(["cat_id", "state_id"], axes):
    eda.daily_totals(sales, calendar, by=by).rolling(28).mean().plot(ax=ax)
    ax.set(title=f"Ventes (moyenne mobile 28 j) par {by}", xlabel="")
savefig("02_sales_by_cat_state")

last_year = sales[DAYS[-365:]].sum(axis=1)
share = last_year.groupby(sales["cat_id"], observed=True).sum() / last_year.sum()
SUMMARY["category_share_last_year"] = share.round(3).to_dict()
share.round(3)"""),

("md", "## 3. Saisonnalités hebdomadaire et annuelle"),

("code", """t = total.join(calendar.set_index("date")[["weekday", "month"]])
order = ["Saturday", "Sunday", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday"]
wd = t.groupby("weekday", observed=True)["sales"].mean().reindex(order)
wd_idx = wd / wd.mean()
mo = t.groupby("month")["sales"].mean()
mo_idx = mo / mo.mean()

fig, axes = plt.subplots(1, 2, figsize=(14, 4))
wd_idx.plot.bar(ax=axes[0], title="Indice jour de la semaine (1 = moyenne)")
mo_idx.plot.bar(ax=axes[1], title="Indice mois (1 = moyenne)")
for ax in axes:
    ax.axhline(1, color="grey", lw=1)
savefig("03_seasonality")

SUMMARY["weekday_index"] = wd_idx.round(3).to_dict()
SUMMARY["month_index"] = {int(k): round(float(v), 3) for k, v in mo_idx.items()}
wd_idx.round(3)"""),

("code", """# Noël : les magasins sont fermés, les ventes tombent à ~0
xmas = total[(total.index.month == 12) & (total.index.day == 25)]["sales"]
SUMMARY["christmas_sales"] = {str(k.date()): int(v) for k, v in xmas.items()}
xmas"""),

("md", """## 4. Intermittence de la demande

Beaucoup de séries produit × magasin vendent zéro la plupart des jours. On les classe avec
la méthode **Syntetos-Boylan** (ADI = intervalle moyen entre deux ventes, CV² = variabilité
des quantités vendues). Cela guidera le choix de la fonction de perte (Tweedie plutôt que MSE)."""),

("code", """prof = eda.demand_profile(sales, last_n_days=365)
counts = prof["profile"].value_counts(normalize=True).round(3)
SUMMARY["demand_profile_share"] = counts.to_dict()
SUMMARY["median_zero_share"] = round(float(prof["zero_share"].median()), 3)

fig, axes = plt.subplots(1, 2, figsize=(14, 4))
prof["zero_share"].plot.hist(bins=40, ax=axes[0], title="Part de jours à 0 vente par série (365 derniers jours)")
pd.crosstab(prof["cat_id"], prof["profile"], normalize="index").plot.bar(
    stacked=True, ax=axes[1], title="Profil de demande par catégorie")
axes[1].legend(bbox_to_anchor=(1, 1))
savefig("04_intermittency")
counts"""),

("md", "## 5. Événements et SNAP"),

("code", """t = total.join(calendar.set_index("date")[["event_type_1", "snap_CA", "snap_TX", "snap_WI"]])
t = t[t.index.strftime("%m-%d") != "12-25"]  # on exclut Noël (fermeture)
base = t.loc[t["event_type_1"].isna(), "sales"].mean()
ev = (t.groupby("event_type_1", observed=True)["sales"].mean() / base - 1).round(3)
SUMMARY["event_uplift_vs_normal_day"] = ev.to_dict()

# SNAP (aides alimentaires) : effet attendu sur FOODS, dans l'état concerné
foods_state = eda.daily_totals(sales[sales["cat_id"] == "FOODS"], calendar, by="state_id")
cal_idx = calendar.set_index("date")
snap_effect = {}
for st in foods_state.columns:
    s = foods_state[st]
    flag = cal_idx.loc[s.index, f"snap_{st}"]
    snap_effect[st] = round(float(s[flag == 1].mean() / s[flag == 0].mean() - 1), 3)
SUMMARY["snap_uplift_foods"] = snap_effect

fig, axes = plt.subplots(1, 2, figsize=(14, 4))
ev.plot.bar(ax=axes[0], title="Écart des ventes un jour d'événement vs jour normal")
pd.Series(snap_effect).plot.bar(ax=axes[1], title="Hausse des ventes FOODS les jours SNAP")
for ax in axes:
    ax.axhline(0, color="grey", lw=1)
savefig("05_events_snap")
print(ev, snap_effect, sep="\\n")"""),

("md", "## 6. Prix et lancements de produits"),

("code", """# Nombre de changements de prix par série
p = prices.sort_values(["store_id", "item_id", "wm_yr_wk"])
changes = p.groupby(["store_id", "item_id"], observed=True)["sell_price"].apply(lambda s: (s.diff().fillna(0) != 0).sum())
SUMMARY["price_changes_per_series_median"] = float(changes.median())
SUMMARY["share_series_with_price_change"] = round(float((changes > 0).mean()), 3)

# Produits lancés après le début de l'historique : les zéros avant le premier prix ne sont pas de la demande
first_week = p.groupby(["store_id", "item_id"], observed=True)["wm_yr_wk"].min()
SUMMARY["share_series_launched_later"] = round(float((first_week > calendar["wm_yr_wk"].min()).mean()), 3)
print(SUMMARY["price_changes_per_series_median"], SUMMARY["share_series_with_price_change"], SUMMARY["share_series_launched_later"])"""),

("md", """## 7. Jeu de données au format long

On garde les **2 dernières années** (730 jours) : assez pour capter la saisonnalité annuelle,
tout en restant dans la mémoire d'un notebook Kaggle. Les jours avant le lancement d'un produit
dans un magasin sont retirés."""),

("code", """long = data.to_long(sales, calendar, prices, last_n_days=730)
out = data.save_frame(long, config.PROCESSED_DIR / "sales_long_730d")
SUMMARY["long_rows"] = len(long)
SUMMARY["long_memory_mb"] = round(mem(long))
print(f"{len(long):,} lignes, {mem(long):.0f} Mo -> {out}")
long.head()"""),

("md", "## 8. Résumé (à copier pour la suite du projet)"),

("code", """print(json.dumps(SUMMARY, indent=1, ensure_ascii=False, default=str))
(config.FIG_DIR.parent / "eda_summary.json").write_text(json.dumps(SUMMARY, indent=1, ensure_ascii=False, default=str))"""),
]


def build(path: Path) -> None:
    cells = []
    for kind, src in CELLS:
        lines = src.splitlines(keepends=True)
        if kind == "md":
            cells.append({"cell_type": "markdown", "metadata": {}, "source": lines})
        else:
            cells.append({"cell_type": "code", "metadata": {}, "execution_count": None,
                          "outputs": [], "source": lines})
    nb = {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    path.write_text(json.dumps(nb, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    out = Path(__file__).resolve().parents[1] / "notebooks" / "01_exploration.ipynb"
    build(out)
    print("->", out)
