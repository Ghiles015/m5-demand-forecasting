# M5 Demand Forecasting & Inventory Optimization

Prévision de la demande journalière de 30 490 produits Walmart (dataset M5) et traduction
des prévisions en niveaux de stock, avec un pipeline industrialisé de bout en bout.

> 🚧 Projet en cours. Étape actuelle : **1/8, exploration des données**.

## Objectifs

1. Prévoir les ventes à 28 jours par produit × magasin.
2. Comparer des baselines (naïf saisonnier) à un modèle LightGBM, avec un backtesting temporel.
3. Convertir les prévisions en stock de sécurité et chiffrer les ruptures et le surstock évités.
4. Expliquer les prévisions (SHAP) et industrialiser : Prefect, MLflow, FastAPI, Docker, Streamlit, suivi du drift.

## Données

[M5 Forecasting - Accuracy](https://www.kaggle.com/competitions/m5-forecasting-accuracy/data) :
ventes journalières Walmart (2011–2016) sur 3 États, 10 magasins et 3 catégories, avec calendrier
(événements, aides SNAP) et prix hebdomadaires.

Les données ne sont **pas** incluses dans ce dépôt (règlement Kaggle : usage non commercial, pas de
redistribution). Pour les récupérer :

```bash
pip install kaggle
kaggle competitions download -c m5-forecasting-accuracy -p data/raw
unzip data/raw/m5-forecasting-accuracy.zip -d data/raw
```

Pour tester le code sans les vraies données, un générateur produit un jeu factice au même format :

```bash
python scripts/make_fake_data.py --out data/raw
```

## Structure

```
├── data/
│   ├── raw/            # CSV M5 (non versionnés)
│   └── processed/      # données transformées (non versionnées)
├── notebooks/
│   └── 01_exploration.ipynb
├── reports/figures/    # graphiques générés
├── scripts/
│   ├── make_fake_data.py
│   └── build_notebook_01.py
├── src/m5/
│   ├── config.py       # chemins (local et Kaggle)
│   ├── data.py         # chargement mémoire-efficace, format long
│   └── eda.py          # analyses (profil de demande Syntetos-Boylan…)
└── tests/
```

## Installation

```bash
python -m venv .venv && source .venv/bin/activate   # Windows : .venv\Scripts\activate
pip install -r requirements.txt
pytest
```

## Feuille de route

- [x] 1. Exploration des données
- [ ] 2. Baselines et backtesting
- [ ] 3. LightGBM et feature engineering
- [ ] 4. Passage de la prévision au stock
- [ ] 5. Explicabilité (SHAP)
- [ ] 6. Pipeline Prefect + MLflow, API FastAPI, Docker
- [ ] 7. Dashboard Streamlit et suivi du drift
- [ ] 8. Résultats et conclusions

## Auteur

Ghiles Aliche — M2 Data Science, Polytech Nantes
