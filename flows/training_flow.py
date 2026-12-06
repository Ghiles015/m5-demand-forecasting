"""Flow d'entraînement orchestré avec Prefect et suivi dans MLflow.

Étapes : chargement -> backtest (valid_3 + test) -> modèle final -> analyses
(stocks, SHAP, drift) -> export des artefacts lus par l'API et le dashboard.

Exemples :
    # pipeline complet (≈ 1 h sur Kaggle ; demande beaucoup de RAM en local)
    python flows/training_flow.py --data-dir data/raw

    # sur un seul magasin, réglage rapide : idéal sur un PC
    python flows/training_flow.py --data-dir data/raw --stores CA_1 --fast

    # démo sur données factices
    python scripts/make_fake_data.py --out data/fake && python flows/training_flow.py --data-dir data/fake --fast

Prefect et MLflow sont optionnels : sans eux, le flow s'exécute comme un script.
Suivi MLflow : `mlflow ui` puis http://localhost:5000
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from m5 import analysis, pipeline  # noqa: E402

try:
    from prefect import flow
    from prefect import task as _prefect_task

    try:  # Prefect 3 : pas de mise en cache (les DataFrames volumineux ne se hachent pas bien)
        from prefect.cache_policies import NO_CACHE

        def task(**kw):
            return _prefect_task(cache_policy=NO_CACHE, **kw)
    except ImportError:  # Prefect 2
        def task(**kw):
            return _prefect_task(**kw)
except ImportError:  # Prefect absent : décorateurs neutres
    def task(**_):
        return lambda f: f

    def flow(**_):
        return lambda f: f


@task(name="charger les données")
def load(data_dir, stores):
    return pipeline.load_inputs(data_dir, stores)


@task(name="backtest et modèle final")
def train(sales, calendar, prices, cfg):
    return pipeline.run(sales, calendar, prices, cfg)


@task(name="analyses : stocks, SHAP, drift")
def analyse(run_result, sales, out_dir):
    return analysis.run_all(run_result, sales, out_dir)


@task(name="exporter les artefacts")
def export(out_dir, run_result, sales, calendar, prices, cfg, extra):
    return pipeline.export_artifacts(out_dir, run_result, sales, calendar, prices, cfg, extra)


def log_mlflow(cfg, run_result, extra, out_dir, experiment="m5-demand-forecasting"):
    try:
        import mlflow
    except ImportError:
        print("MLflow non installé : suivi ignoré.")
        return
    mlflow.set_experiment(experiment)
    with mlflow.start_run():
        mlflow.log_params({k: v for k, v in cfg.params.items()} | {
            "train_days": cfg.train_days, "sample_frac": cfg.sample_frac, "backend": cfg.backend})
        for r in run_result.results.itertuples():
            mlflow.log_metric(f"{r.fold}_{r.model}_wrmsse", r.wrmsse)
            mlflow.log_metric(f"{r.fold}_{r.model}_wape", r.wape)
        for k, v in (extra.get("inventory") or {}).items():
            if isinstance(v, (int, float)):
                mlflow.log_metric(f"inventory_{k}", v)
        mlflow.log_artifact(str(Path(out_dir) / "metrics.json"))
        if (Path(out_dir) / "model").exists():
            mlflow.log_artifacts(str(Path(out_dir) / "model"), artifact_path="model")


@flow(name="m5-training")
def training_flow(data_dir: str | None = None, out_dir: str = str(ROOT / "artifacts"),
                  stores: list[str] | None = None, fast: bool = False, backend: str = "auto"):
    cfg = pipeline.TrainConfig.fast(backend=backend) if fast else pipeline.TrainConfig(backend=backend)
    sales, calendar, prices = load(data_dir, stores)
    run_result = train(sales, calendar, prices, cfg)
    extra = analyse(run_result, sales, out_dir)
    export(out_dir, run_result, sales, calendar, prices, cfg, extra)
    log_mlflow(cfg, run_result, extra, out_dir)
    print(pipeline.summary_table(run_result.results).round(3).to_string())
    print(f"Artefacts écrits dans {out_dir}")
    return out_dir


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", default=None, help="dossier des CSV M5 (défaut : data/raw)")
    p.add_argument("--out-dir", default=str(ROOT / "artifacts"))
    p.add_argument("--stores", nargs="*", default=None, help="ex. CA_1 TX_2")
    p.add_argument("--fast", action="store_true", help="réglage rapide")
    p.add_argument("--backend", default="auto", choices=["auto", "lightgbm", "sklearn"])
    a = p.parse_args()
    training_flow(a.data_dir, a.out_dir, a.stores, a.fast, a.backend)
