"""Construit les notebooks du projet à partir des cellules définies ici.

Garder la source des notebooks dans un script rend les diffs Git lisibles.
Usage : python scripts/build_notebooks.py
"""
import json
from pathlib import Path

# Cellule commune : sur Kaggle, récupère la dernière version du repo à chaque exécution.
SETUP = ("code", """import shutil
import subprocess
import sys
from pathlib import Path

# Sur Kaggle : clone du repo pour importer le package m5 (activer Internet dans les paramètres du notebook)
REPO_URL = "https://github.com/Ghiles015/m5-demand-forecasting.git"
ON_KAGGLE = Path("/kaggle/input").exists()

if ON_KAGGLE:
    repo = Path("/kaggle/working/m5-demand-forecasting")
    shutil.rmtree(repo, ignore_errors=True)  # toujours repartir de la dernière version poussée
    subprocess.run(["git", "clone", "--depth", "1", REPO_URL, str(repo)], check=True)
    sys.path.insert(0, str(repo / "src"))
else:
    sys.path.insert(0, str(Path.cwd().parent / "src"))""")

NB01 = [
("md", """# 01 — Exploration des données M5

**Objectif** : comprendre la structure de la demande (hiérarchie, saisonnalités, intermittence,
effets des événements, du SNAP et des prix) avant de modéliser, puis préparer un jeu de
données au format long pour les étapes suivantes.

Données : [M5 Forecasting - Accuracy](https://www.kaggle.com/competitions/m5-forecasting-accuracy/data)
(Walmart, 30 490 séries produit × magasin, 1 941 jours)."""),

SETUP,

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


NB02 = [
("md", """# 02 — Baselines et backtesting

**Objectif** : fixer la barre à battre. Un modèle de machine learning n'a de valeur que s'il fait
nettement mieux que les méthodes simples utilisées depuis longtemps en supply chain.

**Protocole** (aucun split aléatoire : on ne prédit jamais le passé avec le futur) :
- 3 fenêtres de **validation** de 28 jours (d_1830–1857, d_1858–1885, d_1886–1913), pour comparer les modèles ;
- 1 fenêtre de **test** (d_1914–1941), regardée seulement pour rapporter le score final.

**Métrique** : WRMSSE, la métrique officielle de M5 (12 niveaux de hiérarchie, pondérés par le chiffre
d'affaires). On suit aussi le WAPE et le biais au niveau produit × magasin, plus parlants pour le métier."""),

SETUP,

("code", """import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from m5 import backtest, baselines, config, data

config.ensure_dirs()
plt.rcParams.update({"figure.figsize": (12, 4), "axes.spines.top": False, "axes.spines.right": False})
SUMMARY = {}

def savefig(name):
    plt.tight_layout()
    plt.savefig(config.FIG_DIR / f"{name}.png", dpi=120)
    plt.show()

calendar = data.load_calendar()
prices = data.load_prices()
sales = data.load_sales()
folds = backtest.make_folds(len(data.day_columns(sales)))
pd.DataFrame([{"fold": f.name, "cutoff": f.cutoff, "fenêtre": f"d_{f.window[0]} → d_{f.window[1]}"} for f in folds])"""),

("md", """## 1. Les baselines

| Modèle | Idée |
|---|---|
| `naive` | demain = aujourd'hui |
| `seasonal_naive` | les 4 prochaines semaines = la dernière semaine |
| `moving_average_28` | moyenne des 28 derniers jours |
| `seasonal_ma_4w` | pour chaque jour de semaine, moyenne des 4 derniers |
| `ma28_x_weekday` | niveau = moyenne 28 j, forme = profil jour de semaine global |
| `croston_sba` | méthode dédiée à la demande intermittente (75 % des séries d'après l'exploration) |"""),

("code", """%%time
results, by_level, forecasts = backtest.run_backtest(sales, calendar, prices, baselines.BASELINES, folds)
summary = backtest.summarize(results)
summary.round(3)"""),

("code", """valid = results[results["fold"].str.startswith("valid")]
order = summary.index.tolist()

fig, axes = plt.subplots(1, 2, figsize=(14, 4))
pivot = valid.pivot(index="model", columns="fold", values="wrmsse").loc[order]
pivot.plot.barh(ax=axes[0], title="WRMSSE par fold de validation (plus bas = mieux)")
axes[0].invert_yaxis()
summary["valid_bias"].loc[order].plot.barh(ax=axes[1], title="Biais au niveau produit × magasin (0 = pas de biais)")
axes[1].axvline(0, color="grey", lw=1)
axes[1].invert_yaxis()
savefig("06_baselines_wrmsse")"""),

("md", """## 2. Où se fait l'erreur ? Décomposition par niveau de hiérarchie

Les niveaux agrégés (total, état, magasin) sont des séries lisses : un petit biais systématique y coûte
cher. Les niveaux fins (produit × magasin) sont dominés par le bruit de la demande intermittente."""),

("code", """best = order[0]
lv = (by_level[by_level["fold"].str.startswith("valid")]
      .groupby(["model", "level"], sort=False)["wrmsse"].mean().unstack(0))
lv = lv[[best, "seasonal_naive", "croston_sba"]] if best not in ("seasonal_naive", "croston_sba") else lv[order[:3]]
lv.plot.bar(figsize=(14, 4), title="WRMSSE par niveau de hiérarchie (validation)")
savefig("07_wrmsse_by_level")
lv.round(3)"""),

("md", "## 3. Les prévisions sur le test, au niveau total"),

("code", """test_fold = folds[-1]
days = data.day_columns(sales)
Y = sales[days].to_numpy(np.float32)
dates = calendar.set_index("d").loc[days, "date"]
hist = slice(test_fold.cutoff - 56, test_fold.cutoff)
win = slice(test_fold.cutoff, test_fold.cutoff + 28)

fig, ax = plt.subplots(figsize=(14, 4))
ax.plot(dates.iloc[hist], Y[:, hist].sum(0), color="black", label="historique")
ax.plot(dates.iloc[win], Y[:, win].sum(0), color="black", ls="--", label="réel (test)")
for m in dict.fromkeys([best, "seasonal_naive", "croston_sba"]):
    ax.plot(dates.iloc[win], forecasts["test"][m].sum(0), label=m)
ax.set(title="Ventes totales : réel vs prévisions des baselines (fenêtre de test)", ylabel="unités / jour")
ax.legend(loc="upper left", bbox_to_anchor=(1, 1))
savefig("08_test_forecasts_total")"""),

("md", """## 4. Résumé"""),

("code", """SUMMARY["best_baseline"] = best
SUMMARY["baselines"] = summary.round(4).reset_index().to_dict(orient="records")
SUMMARY["wrmsse_by_level_best"] = lv[best].round(4).to_dict() if best in lv else {}
results.to_csv(config.FIG_DIR.parent / "baselines_results.csv", index=False)
(config.FIG_DIR.parent / "baselines_summary.json").write_text(json.dumps(SUMMARY, indent=1, ensure_ascii=False, default=str))
print(json.dumps(SUMMARY, indent=1, ensure_ascii=False, default=str))"""),
]

NB03 = [
("md", """# 03 — LightGBM, stocks, explicabilité et drift

Ce notebook fait tourner **tout le pipeline de modélisation** sur les vraies données et produit les
artefacts utilisés par l'API et le dashboard.

| Section | Contenu |
|---|---|
| 1 | Modèle global LightGBM (perte Tweedie), évalué sur `valid_3` et `test` contre les baselines |
| 2 | Où le modèle gagne : décomposition par niveau de hiérarchie |
| 3 | De la prévision au stock : stock nécessaire à taux de service égal |
| 4 | Explicabilité : valeurs SHAP |
| 5 | Drift des données et stabilité de l'erreur |
| 6 | Export des artefacts (à télécharger) |

⏱️ **Durée** : ~45–75 min avec `FAST = False` (3 entraînements), ~15–25 min avec `FAST = True`.
Conseil : lance-le avec **Save Version → Save & Run All**, il tourne alors en arrière-plan."""),

SETUP,

("code", """import json
import shutil

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from m5 import analysis, config, explain, features, model, pipeline

FAST = False  # True : ~3x plus rapide, scores un peu moins bons

config.ensure_dirs()
plt.rcParams.update({"figure.figsize": (12, 4), "axes.spines.top": False, "axes.spines.right": False})
OUT = config.ROOT / "artifacts"
cfg = pipeline.TrainConfig.fast() if FAST else pipeline.TrainConfig()
print("Moteur :", model.resolve_backend(cfg.backend), "| réglage :", "rapide" if FAST else "complet")

def savefig(name):
    plt.tight_layout()
    plt.savefig(config.FIG_DIR / f"{name}.png", dpi=120)
    plt.show()

sales, calendar, prices = pipeline.load_inputs()
print(f"{len(sales):,} séries")"""),

("md", """## 1. Le modèle

**Features** (33 au total), toutes calculées sans regarder le futur :
- **historique de ventes décalé d'au moins 28 jours** : lags 28 à 56, moyennes et écarts-types glissants
  (7 à 112 jours), même jour de semaine sur 4 semaines, part de jours à zéro, tendance ;
- **prix** : prix, prix relatif à la moyenne et au maximum (promotions), variation hebdomadaire, ancienneté du produit ;
- **calendrier** : jour de semaine, mois, jour du mois, événements, **SNAP de l'État du magasin** ;
- **identifiants** : produit, département, catégorie, magasin, État (variables catégorielles).

Comme le plus petit décalage est de 28 jours (= l'horizon), **un seul modèle prévoit les 28 jours d'un coup**,
sans prévision récursive. Le test `test_features_have_no_leakage` vérifie qu'aucune feature n'utilise le futur.

**Perte Tweedie** : adaptée à une demande intermittente (75 % des séries d'après l'exploration).

**Protocole** : pour chaque fold, entraînement jusqu'à C-28, arrêt précoce sur C-27…C, prévision C+1…C+28.
Le modèle final est ré-entraîné jusqu'au dernier jour connu et prévoit les 28 jours suivants."""),

("code", """%%time
run = pipeline.run(sales, calendar, prices, cfg)"""),

("code", """table = pipeline.summary_table(run.results)
best_baseline = table.drop(index="lightgbm")["valid_3_wrmsse"].idxmin()
gain = 1 - table.loc["lightgbm", "test_wrmsse"] / table.loc[best_baseline, "test_wrmsse"]
SUMMARY = {"best_baseline": best_baseline, "test_wrmsse_lightgbm": round(float(table.loc["lightgbm", "test_wrmsse"]), 4),
           "test_wrmsse_best_baseline": round(float(table.loc[best_baseline, "test_wrmsse"]), 4),
           "wrmsse_improvement_vs_best_baseline": round(float(gain), 4),
           "train_infos": run.infos}
print(f"LightGBM vs meilleure baseline ({best_baseline}) sur le test : {gain:.1%} d'erreur WRMSSE en moins")

ax = table[["valid_3_wrmsse", "test_wrmsse"]].plot.barh(figsize=(10, 4), title="WRMSSE (plus bas = mieux)")
ax.invert_yaxis()
savefig("09_lightgbm_vs_baselines")
table.round(3)"""),

("md", "## 2. Où le modèle gagne-t-il ?"),

("code", """lv = (run.by_level[run.by_level["fold"] == "test"]
      .pivot(index="level", columns="model", values="wrmsse")[["lightgbm", best_baseline]])
lv = lv.loc[sorted(lv.index, key=lambda s: int(s.split("_")[0]))]
lv.plot.bar(figsize=(14, 4), title="WRMSSE par niveau de hiérarchie (test)")
savefig("10_wrmsse_by_level_lgbm")
lv.round(3)"""),

("code", """# Ventes totales : réel, prévision LightGBM sur le test, puis prévision des 28 jours futurs
n_days = len(pipeline.data.day_columns(sales))
dates = calendar.set_index("d_num")["date"]
Y = sales[pipeline.data.day_columns(sales)].to_numpy(np.float32)
test_cut = n_days - 28
fig, ax = plt.subplots(figsize=(14, 4))
ax.plot(dates.loc[test_cut - 55:test_cut], Y[:, test_cut - 56:test_cut].sum(0), color="black", label="historique")
ax.plot(dates.loc[test_cut + 1:n_days], Y[:, test_cut:].sum(0), color="black", ls="--", label="réel (test)")
ax.plot(dates.loc[test_cut + 1:n_days], run.forecasts["test"]["lightgbm"].sum(0), label="LightGBM (test)")
ax.plot(dates.loc[test_cut + 1:n_days], run.forecasts["test"][best_baseline].sum(0), label=f"{best_baseline} (test)")
ax.plot(dates.loc[n_days + 1:n_days + 28], run.future_forecast.sum(0), label="LightGBM : 28 jours futurs")
ax.set(title="Ventes totales Walmart", ylabel="unités / jour")
ax.legend(loc="upper left", bbox_to_anchor=(1, 1))
savefig("11_forecast_total")"""),

("md", """## 3 à 5. Stocks, explicabilité, drift

`analysis.run_all` calcule les trois analyses et écrit les CSV dans les artefacts."""),

("code", """%%time
extra = analysis.run_all(run, sales, OUT)
extra["inventory"]"""),

("md", """### 3. De la prévision au stock

Réapprovisionnement hebdomadaire simulé sur les 4 semaines de test : stock cible = prévision + z × σ,
avec σ calibré sur la validation. Une meilleure prévision réduit l'incertitude, donc le **stock de sécurité**
nécessaire pour un même taux de service."""),

("code", """front = pd.read_csv(OUT / "inventory_frontier.csv")
fig, ax = plt.subplots(figsize=(10, 5))
for m, g in front.groupby("model"):
    g = g.sort_values("stock_value")
    ax.plot(g["stock_value"] / 1e6, g["fill_rate"], marker="o", label=m)
ax.set(title="Taux de service obtenu selon le stock mis en rayon (test)",
       xlabel="valeur du stock cible (M$ cumulés sur 4 semaines)", ylabel="taux de service (demande servie)")
ax.legend()
savefig("12_inventory_frontier")
for k, v in extra["inventory"].items():
    if k.startswith("stock_value_reduction"):
        print(f"{k} : {v:.1%} de stock en moins pour le même taux de service")"""),

("md", """### 4. Explicabilité (SHAP)

Valeurs SHAP exactes calculées par LightGBM sur un échantillon des prévisions futures.
Avec la perte Tweedie, une contribution de +0.1 multiplie la prévision par e^0.1 ≈ 1.105."""),

("code", """if not (OUT / "shap_importance.csv").exists():
    raise SystemExit("SHAP indisponible avec le modèle de secours : installe LightGBM.")
imp = pd.read_csv(OUT / "shap_importance.csv")
fig, axes = plt.subplots(1, 2, figsize=(15, 5), gridspec_kw={"width_ratios": [2, 1]})
imp.head(20).iloc[::-1].plot.barh(x="feature", y="mean_abs_shap", ax=axes[0], legend=False,
                                   title="Top 20 variables (moyenne des |SHAP|)")
imp.groupby("group")["share"].sum().sort_values().plot.barh(ax=axes[1], title="Part par famille de variables")
savefig("13_shap_importance")
SUMMARY["shap_by_group"] = extra.get("shap_by_group")
imp.head(10)"""),

("code", """# Exemple : pourquoi cette prévision ? (série FOODS_3 la plus vendue, premier jour futur)
_, contrib, X = analysis.shap_analysis(run, sample=5000)
assert contrib is not None, "SHAP nécessite LightGBM"
row = X[X["item_id"].astype(str).str.startswith("FOODS_3")].sort_values("rmean_28").index[-1]
print(X.loc[row, ["item_id", "store_id", "date"]].to_dict(), "| prévision :",
      round(float(run.final_model.predict(X.loc[[row]])[0]), 2))
explain.explain_row(contrib, X, row)"""),

("md", """### 5. Drift et stabilité

PSI entre l'année d'entraînement et la période à prévoir (< 0.1 stable, > 0.25 alerte).
Les variables de calendrier, qui changent par construction, ne sont pas suivies."""),

("code", """drift = pd.read_csv(OUT / "drift_report.csv")
perf = pd.read_csv(OUT / "weekly_performance.csv")
print("Variables en alerte :", extra["drift_alerts"] or "aucune")
print(perf.round(3).to_string(index=False))
drift.head(10)"""),

("md", """## 6. Export des artefacts

Le fichier **`m5_artifacts.zip`** apparaît dans l'onglet *Output* (panneau de droite) : télécharge-le,
puis décompresse-le à la racine du projet (dossier `artifacts/`). Il contient le modèle, les prévisions,
les analyses et les figures pour le README."""),

("code", """pipeline.export_artifacts(OUT, run, sales, calendar, prices, cfg, {**extra, **SUMMARY})
shutil.copytree(config.FIG_DIR, OUT / "figures", dirs_exist_ok=True)
for name in ["eda_summary.json", "baselines_summary.json", "baselines_results.csv"]:
    if (config.FIG_DIR.parent / name).exists():
        shutil.copy(config.FIG_DIR.parent / name, OUT / name)
archive = shutil.make_archive("/kaggle/working/m5_artifacts" if ON_KAGGLE else str(config.ROOT / "m5_artifacts"),
                              "zip", OUT.parent, OUT.name)
print("Archive :", archive)
print(json.dumps({k: v for k, v in SUMMARY.items() if k != "train_infos"}, indent=1, ensure_ascii=False))"""),
]


NOTEBOOKS = {"01_exploration.ipynb": NB01, "02_baselines.ipynb": NB02, "03_modelisation.ipynb": NB03}


def build(cells, path: Path) -> None:
    out = []
    for kind, src in cells:
        lines = src.splitlines(keepends=True)
        if kind == "md":
            out.append({"cell_type": "markdown", "metadata": {}, "source": lines})
        else:
            out.append({"cell_type": "code", "metadata": {}, "execution_count": None,
                        "outputs": [], "source": lines})
    nb = {
        "cells": out,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    path.write_text(json.dumps(nb, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    nb_dir = Path(__file__).resolve().parents[1] / "notebooks"
    for name, cells in NOTEBOOKS.items():
        build(cells, nb_dir / name)
        print("->", nb_dir / name)
