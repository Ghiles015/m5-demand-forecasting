# M5 Demand Forecasting & Inventory Optimization

![tests](https://github.com/Ghiles015/m5-demand-forecasting/actions/workflows/tests.yml/badge.svg)
![python](https://img.shields.io/badge/python-3.11-blue)
![LightGBM](https://img.shields.io/badge/model-LightGBM-green)
[![Kaggle](https://img.shields.io/badge/Kaggle-notebook%20exécuté-20BEFF?logo=kaggle)](https://www.kaggle.com/code/gesta06/m5-lightgbm-stocks-shap-et-drift)

Prévision de la demande journalière de **30 490 produits Walmart** (dataset M5) à 28 jours, et
traduction des prévisions en **niveaux de stock**, avec un pipeline industrialisé de bout en bout :
orchestration (Prefect), suivi des expériences (MLflow), API (FastAPI), dashboard (Streamlit),
conteneurisation (Docker), tests et intégration continue.

**Question métier** : combien de stock mettre en rayon pour chaque produit et chaque magasin,
pour servir la demande sans immobiliser trop de marchandise ?

## Résultats

<!-- RESULTS:START -->
### En bref

- **WRMSSE sur le test : 0.582** pour LightGBM contre 0.752 pour la meilleure baseline (`seasonal_ma_4w`), soit **22.7% d'erreur en moins**.
- WAPE au niveau produit × magasin : 73.7% (baseline : 76.5%).
- **Stocks** : pour servir 95 % de la demande, il faut **10.1% de stock en moins** qu'avec la baseline `ma28_x_weekday`.
- Avec un objectif de service de 95 %, ruptures sur 3.0% des semaines-produits contre 4.1% avec `ma28_x_weekday`.
- **SHAP** : historique de ventes 70.0%, identifiants 15.1%, calendrier 8.3% de l'effet total.
- **Drift** : aucune variable en alerte (PSI).

### Comparaison des modèles

| Modèle | WRMSSE valid | WRMSSE test | WAPE test | Biais test |
|---|---|---|---|---|
| **lightgbm** | 0.563 | 0.582 | 73.7% | -2.7% |
| ma28_x_weekday | 0.680 | 0.751 | 72.8% | -3.9% |
| seasonal_ma_4w | 0.655 | 0.752 | 76.5% | -3.9% |
| seasonal_naive | 0.923 | 0.870 | 86.2% | -7.4% |
| moving_average_28 | 1.097 | 1.082 | 73.9% | -3.9% |
| croston_sba | 1.121 | 1.095 | 74.5% | -5.3% |
| naive | 1.486 | 1.464 | 95.2% | +13.2% |

Entraînement : 130 itérations, 4.2 min par modèle (moteur : lightgbm).

**Prévision des ventes totales**

![Prévision des ventes totales](reports/figures/11_forecast_total.png)

**LightGBM vs baselines**

![LightGBM vs baselines](reports/figures/09_lightgbm_vs_baselines.png)

**Stock nécessaire selon le taux de service**

![Stock nécessaire selon le taux de service](reports/figures/12_inventory_frontier.png)

**Importance SHAP**

![Importance SHAP](reports/figures/13_shap_importance.png)

**Erreur par niveau de hiérarchie**

![Erreur par niveau de hiérarchie](reports/figures/10_wrmsse_by_level_lgbm.png)
<!-- RESULTS:END -->

## Architecture

```mermaid
flowchart LR
    A[(CSV M5<br/>Kaggle)] --> B[Features<br/>lags ≥ 28 j, prix,<br/>calendrier, SNAP]
    B --> C[LightGBM<br/>Tweedie]
    C --> D[Backtesting<br/>WRMSSE vs baselines]
    C --> E[Prévisions<br/>28 jours]
    E --> F[Stock de sécurité<br/>& recommandations]
    C --> G[SHAP]
    B --> H[Drift PSI]
    D & E & F & G & H --> I[(artefacts/)]
    I --> J[API FastAPI]
    I --> K[Dashboard Streamlit]
    subgraph Orchestration
      direction LR
      P[Prefect flow] -.-> B
      M[MLflow] -.-> D
    end
```

## Démarche

| Étape | Où | Ce qui est fait |
|---|---|---|
| 1. Exploration | [`01_exploration`](notebooks/01_exploration.ipynb) | hiérarchie, saisonnalités, intermittence (Syntetos-Boylan), SNAP, prix |
| 2. Baselines | [`02_baselines`](notebooks/02_baselines.ipynb) | WRMSSE (métrique officielle, 12 niveaux), 6 baselines, backtesting sur 3 folds + test |
| 3. Modèle | [`03_modelisation`](notebooks/03_modelisation.ipynb) §1–2 | LightGBM global, perte Tweedie, 33 features sans fuite |
| 4. Stocks | §3 · [`inventory.py`](src/m5/inventory.py) | réapprovisionnement hebdomadaire simulé, stock nécessaire à taux de service égal |
| 5. Explicabilité | §4 · [`explain.py`](src/m5/explain.py) | valeurs SHAP exactes (TreeSHAP), explication d'une prévision |
| 6. Industrialisation | [`flows/`](flows/training_flow.py), [`api/`](api/main.py), [`Dockerfile`](Dockerfile) | Prefect, MLflow, FastAPI, Docker, CI GitHub Actions |
| 7. Suivi | [`dashboard/`](dashboard/app.py) · [`monitoring.py`](src/m5/monitoring.py) | dashboard, drift (PSI), stabilité de l'erreur par semaine |

## Ce que montre l'exploration

| Constat | Chiffre | Conséquence pour la modélisation |
|---|---|---|
| Croissance de la demande | 26 300 → 41 800 unités/jour de 2011 à 2016 (+59 %) | features de niveau récent, pas de moyenne historique longue |
| Poids de l'alimentaire | FOODS = 66 % des volumes | FOODS pèse le plus dans la métrique pondérée |
| Saisonnalité hebdomadaire | samedi/dimanche +20 %, mardi–jeudi −12 % | jour de la semaine = feature clé |
| **Demande intermittente** | 75 % des séries intermittentes, 12 % « lumpy » ; une série médiane vend 0 un jour sur 1,6 | perte Tweedie ; WAPE plutôt que MAPE |
| Aides alimentaires SNAP | FOODS +10 % (CA), +16 % (TX), +30 % (WI) | SNAP propre à l'État du magasin |
| Lancements de produits | 64 % des séries démarrent après 2011 | zéros avant le premier prix retirés |
| Prix | 73 % des séries ont au moins un changement de prix | prix relatif, détection de promotions |

## Choix techniques

- **Pas de split aléatoire.** Backtesting temporel : 3 fenêtres de validation de 28 jours, puis une fenêtre de
  test jamais utilisée pour régler quoi que ce soit. L'arrêt précoce se fait sur les 28 jours précédant la coupure.
- **Pas de fuite d'information.** Toutes les features de demande sont décalées d'au moins 28 jours (l'horizon) :
  un seul modèle prévoit les 28 jours, sans récursion. Un test unitaire le vérifie
  (`test_features_have_no_leakage`).
- **Un modèle global** pour toutes les séries : les produits peu vendus profitent des motifs appris sur les autres.
- **Perte Tweedie** : adaptée aux ventes à forte proportion de zéros.
- **Métrique officielle (WRMSSE)** réimplémentée sur les 12 niveaux de la hiérarchie, pondérée par le chiffre d'affaires.
- **Stocks** : incertitude σ² = k × prévision, k calibré par magasin × département sur la validation ;
  comparaison des modèles à taux de service égal plutôt qu'à erreur égale.
- **Biais de Croston** : la correction SBA (×0,95) crée un biais de −4 % négligeable par produit mais coûteux
  une fois agrégé, ce qui explique son mauvais score WRMSSE.

## Reproduire

Les données ne sont **pas** incluses (règlement Kaggle : usage non commercial, pas de redistribution).

**Sur Kaggle (recommandé pour l'entraînement complet)** : importer les notebooks depuis GitHub dans un notebook de la
compétition, activer Internet, *Run All*. Le notebook 03 produit `m5_artifacts.zip`.

**En local**

```bash
python -m venv .venv && source .venv/bin/activate      # Windows : .venv\Scripts\activate
pip install -r requirements.txt
pytest                                                  # 21 tests sur données factices

# Données M5 dans data/raw (kaggle competitions download -c m5-forecasting-accuracy)
python flows/training_flow.py --stores CA_1 --fast      # un magasin, ~quelques minutes
python flows/training_flow.py                           # complet (≥ 16 Go de RAM)

# ou démo sans les vraies données
python scripts/make_fake_data.py --out data/fake && python flows/training_flow.py --data-dir data/fake --fast

mlflow ui                                               # suivi des expériences : http://localhost:5000
```

**Servir les prévisions** (le dossier `artifacts/` doit exister)

```bash
docker compose up --build
# API       : http://localhost:8000/docs
# Dashboard : http://localhost:8501
```

Exemples d'appels :

```bash
curl http://localhost:8000/forecast/FOODS_3_090/CA_1
curl "http://localhost:8000/stock/FOODS_3_090/CA_1?service_level=0.95&on_hand=10"
```

## Structure

```
├── api/main.py              # API FastAPI
├── dashboard/app.py         # dashboard Streamlit
├── flows/training_flow.py   # flow Prefect + MLflow
├── notebooks/               # 01 exploration · 02 baselines · 03 modélisation
├── scripts/
│   ├── build_notebooks.py   # source des notebooks
│   ├── make_fake_data.py    # données factices au format M5 (tests, démo)
│   └── update_readme.py     # génère la section Résultats
├── src/m5/
│   ├── data.py              # chargement mémoire-efficace
│   ├── features.py          # features matricielles sans fuite
│   ├── model.py             # LightGBM Tweedie (+ secours scikit-learn)
│   ├── pipeline.py          # backtest, modèle final, export des artefacts
│   ├── metrics.py           # WRMSSE, WAPE, biais
│   ├── baselines.py         # naïf, saisonnier, moyennes mobiles, Croston SBA
│   ├── backtest.py          # folds temporels
│   ├── inventory.py         # stock de sécurité, simulation
│   ├── explain.py           # SHAP
│   ├── monitoring.py        # drift (PSI)
│   ├── analysis.py          # stocks + SHAP + drift en une passe
│   └── service.py           # logique de l'API et du dashboard
├── tests/                   # 21 tests (pytest)
├── Dockerfile · docker-compose.yml
└── .github/workflows/tests.yml
```

## Limites et pistes

- Le stock simulé ignore les délais de livraison et les tailles de lots ; un vrai système ajouterait le lead time
  et les contraintes fournisseurs.
- Un seul modèle global ; des modèles par magasin ou par département, ou un ensemble, gagneraient encore en précision.
- Les prévisions sont des points ; des quantiles (compétition M5 Uncertainty) donneraient directement les stocks.
- Le drift est mesuré une fois ; en production, le flow tournerait chaque semaine avec ré-entraînement si alerte.

## Auteur

**Ghiles Aliche** — M2 Data Science, Polytech Nantes · [GitHub](https://github.com/Ghiles015)
