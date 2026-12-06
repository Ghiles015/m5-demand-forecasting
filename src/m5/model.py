"""Modèle global LightGBM avec perte Tweedie.

Pourquoi Tweedie ? La demande est intermittente (75 % des séries d'après
l'exploration) : beaucoup de zéros et une queue de grosses ventes. La perte
Tweedie (entre Poisson et Gamma) modélise ce type de distribution, là où la
MSE pousse vers des prévisions trop lisses.

Pourquoi un modèle global (un seul modèle pour 30 490 séries) ? Les séries
peu vendues n'ont pas assez d'historique seules ; un modèle global apprend
des motifs communs (week-end, SNAP, promotions) sur toutes les séries.

Si LightGBM n'est pas installé, un modèle de secours scikit-learn
(HistGradientBoosting, perte Poisson) permet de faire tourner le pipeline.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from .features import CAT_FEATURES

DEFAULT_PARAMS = {
    "objective": "tweedie",
    "tweedie_variance_power": 1.1,
    "metric": "rmse",
    "learning_rate": 0.05,
    "num_leaves": 127,
    "min_data_in_leaf": 100,
    "feature_fraction": 0.7,
    "bagging_fraction": 0.7,
    "bagging_freq": 1,
    "lambda_l2": 0.1,
    "max_bin": 255,
    "verbose": -1,
    "seed": 42,
    "num_threads": 0,
}


def lightgbm_available() -> bool:
    try:
        import lightgbm  # noqa: F401
        return True
    except ImportError:
        return False


def resolve_backend(backend: str = "auto") -> str:
    if backend == "auto":
        return "lightgbm" if lightgbm_available() else "sklearn"
    if backend == "lightgbm" and not lightgbm_available():
        raise ImportError("LightGBM n'est pas installé : pip install lightgbm")
    return backend


def _to_numeric(X: pd.DataFrame) -> pd.DataFrame:
    """Pour le modèle de secours : catégories -> codes entiers."""
    X = X.copy()
    for c in X.columns:
        if isinstance(X[c].dtype, pd.CategoricalDtype):
            X[c] = X[c].cat.codes.astype("int32")
    return X


@dataclass
class DemandModel:
    features: list[str]
    backend: str = "auto"
    params: dict = field(default_factory=lambda: dict(DEFAULT_PARAMS))
    model: object = None
    best_iteration: int | None = None

    def __post_init__(self):
        self.backend = resolve_backend(self.backend)

    def fit(self, X: pd.DataFrame, y: np.ndarray, X_val: pd.DataFrame | None = None,
            y_val: np.ndarray | None = None, num_boost_round: int = 1500,
            early_stopping_rounds: int = 50, log_every: int = 100) -> "DemandModel":
        X = X[self.features]
        if self.backend == "lightgbm":
            import lightgbm as lgb

            cats = [c for c in self.features if c in CAT_FEATURES]
            dtrain = lgb.Dataset(X, label=y, categorical_feature=cats, free_raw_data=True)
            # On n'évalue que le jeu de validation : évaluer le jeu d'entraînement à chaque
            # itération coûterait cher sur ~13 millions de lignes.
            valid_sets, names, callbacks = None, None, []
            if X_val is not None:
                dval = lgb.Dataset(X_val[self.features], label=y_val, categorical_feature=cats, reference=dtrain)
                valid_sets, names = [dval], ["valid"]
                callbacks = [lgb.log_evaluation(log_every), lgb.early_stopping(early_stopping_rounds, verbose=True)]
            self.model = lgb.train(self.params, dtrain, num_boost_round=num_boost_round,
                                   valid_sets=valid_sets, valid_names=names, callbacks=callbacks)
            self.best_iteration = self.model.best_iteration or num_boost_round
        else:
            from sklearn.ensemble import HistGradientBoostingRegressor

            es = X_val is not None
            self.model = HistGradientBoostingRegressor(
                loss="poisson", learning_rate=0.1, max_iter=min(num_boost_round, 300),
                max_leaf_nodes=63, min_samples_leaf=50, early_stopping=es,
                validation_fraction=0.1 if es else None, n_iter_no_change=20, random_state=42,
            )
            self.model.fit(_to_numeric(X), y)
            self.best_iteration = int(self.model.n_iter_)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        X = X[self.features]
        if self.backend == "lightgbm":
            pred = self.model.predict(X, num_iteration=self.best_iteration)
        else:
            pred = self.model.predict(_to_numeric(X))
        return np.clip(pred, 0, None).astype(np.float32)

    def feature_importance(self) -> pd.DataFrame:
        if self.backend == "lightgbm":
            return pd.DataFrame({
                "feature": self.model.feature_name(),
                "gain": self.model.feature_importance("gain"),
                "split": self.model.feature_importance("split"),
            }).sort_values("gain", ascending=False, ignore_index=True)
        return pd.DataFrame({"feature": self.features, "gain": np.nan, "split": np.nan})

    def contributions(self, X: pd.DataFrame) -> pd.DataFrame | None:
        """Valeurs SHAP exactes (TreeSHAP intégré à LightGBM), en échelle log du Tweedie.

        Dernière colonne = valeur de base. Renvoie None avec le modèle de secours.
        """
        if self.backend != "lightgbm":
            return None
        contrib = self.model.predict(X[self.features], num_iteration=self.best_iteration, pred_contrib=True)
        return pd.DataFrame(contrib, columns=self.features + ["base_value"], index=X.index)

    def save(self, directory: Path) -> Path:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        meta = {"backend": self.backend, "features": self.features,
                "best_iteration": self.best_iteration, "params": self.params}
        (directory / "model_meta.json").write_text(json.dumps(meta, indent=1))
        if self.backend == "lightgbm":
            path = directory / "model.txt"
            self.model.save_model(str(path), num_iteration=self.best_iteration)
        else:
            import joblib

            path = directory / "model.joblib"
            joblib.dump(self.model, path)
        return path

    @classmethod
    def load(cls, directory: Path) -> "DemandModel":
        directory = Path(directory)
        meta = json.loads((directory / "model_meta.json").read_text())
        m = cls(features=meta["features"], backend=meta["backend"], params=meta["params"])
        m.best_iteration = meta["best_iteration"]
        if m.backend == "lightgbm":
            import lightgbm as lgb

            m.model = lgb.Booster(model_file=str(directory / "model.txt"))
            m.best_iteration = None  # le fichier ne contient déjà que les meilleures itérations
        else:
            import joblib

            m.model = joblib.load(directory / "model.joblib")
        return m
