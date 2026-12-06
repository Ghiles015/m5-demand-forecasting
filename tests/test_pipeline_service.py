"""Tests de bout en bout sur données factices : pipeline, analyses, service, API, dashboard.

FastAPI / Streamlit : si les librairies sont installées, on utilise leurs outils
de test officiels ; sinon, de petits substituts vérifient au moins la logique.
"""
import importlib.util
import json
import runpy
import sys
import types
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from m5 import analysis, data, features, inventory, monitoring, pipeline  # noqa: E402
from m5.service import ForecastService, SeriesNotFound  # noqa: E402


@pytest.fixture(scope="module")
def fake_dir(tmp_path_factory):
    spec = importlib.util.spec_from_file_location("make_fake_data", ROOT / "scripts" / "make_fake_data.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    out = tmp_path_factory.mktemp("raw")
    mod.main(out, items_per_dept=3, seed=2)
    return out


@pytest.fixture(scope="module")
def run_artifacts(fake_dir, tmp_path_factory):
    sales, cal, prices = pipeline.load_inputs(fake_dir)
    cfg = pipeline.TrainConfig.fast(backend="sklearn")
    rr = pipeline.run(sales, cal, prices, cfg, log=lambda *_: None)
    out = tmp_path_factory.mktemp("artifacts")
    extra = analysis.run_all(rr, sales, out)
    pipeline.export_artifacts(out, rr, sales, cal, prices, cfg, extra)
    return rr, sales, cal, prices, out


# --- features -----------------------------------------------------------------
def test_features_have_no_leakage(fake_dir):
    """Modifier les ventes après t-28 ne doit changer aucune feature du jour t."""
    sales, cal, prices = pipeline.load_inputs(fake_dir)
    t = 1900
    b1 = features.FeatureBuilder(sales, cal, prices, 1700, 1941)
    s2 = sales.copy()
    later = [f"d_{d}" for d in range(t - 27, 1942)]
    s2[later] = s2[later] + 50
    b2 = features.FeatureBuilder(s2, cal, prices, 1700, 1941)
    f1, f2 = b1.frame(t, t), b2.frame(t, t)
    cols = features.feature_columns()
    pd.testing.assert_frame_equal(f1[cols], f2[cols])


def test_feature_values(fake_dir):
    sales, cal, prices = pipeline.load_inputs(fake_dir)
    b = features.FeatureBuilder(sales, cal, prices, 1600, 1941)
    df = b.frame(1900, 1900).set_index("id")
    sid = sales["id"].iloc[5]
    y = sales.set_index("id").loc[sid]
    assert df.loc[sid, "lag_28"] == y["d_1872"]
    assert df.loc[sid, "rmean_7"] == pytest.approx(np.mean([y[f"d_{d}"] for d in range(1866, 1873)]), rel=1e-5)


def test_future_frame_has_nan_target(fake_dir):
    sales, cal, prices = pipeline.load_inputs(fake_dir)
    b = features.FeatureBuilder(sales, cal, prices, 1700, 1969)
    fut = b.frame(1942, 1969)
    assert fut["sales"].isna().all()
    assert fut["lag_28"].notna().any()
    with pytest.raises(ValueError):
        features.FeatureBuilder(sales, cal, prices, 1700, 1970)


# --- pipeline & analyses ---------------------------------------------------------
def test_run_outputs(run_artifacts):
    rr, sales, *_ = run_artifacts
    assert set(rr.results["fold"]) == {"valid_3", "test"}
    assert "lightgbm" in set(rr.results["model"])
    assert rr.future_forecast.shape == (len(sales), 28)
    assert (rr.future_forecast >= 0).all()
    table = pipeline.summary_table(rr.results)
    assert "test_wrmsse" in table.columns


def test_artifacts_written(run_artifacts):
    *_, out = run_artifacts
    for name in ["metrics.json", "backtest.npz", "drift_report.csv", "inventory_frontier.csv",
                 "weekly_performance.csv", "model/model_meta.json"]:
        assert (out / name).exists(), name
    m = json.loads((out / "metrics.json").read_text())
    assert "inventory" in m and "summary" in m


def test_saved_model_reloads(run_artifacts):
    from m5.model import DemandModel
    rr, *_, out = run_artifacts
    m = DemandModel.load(out / "model")
    X = rr.builder.frame(1942, 1942)
    assert np.allclose(m.predict(X), rr.final_model.predict(X))


def test_inventory_monotonic():
    rng = np.random.default_rng(0)
    actual = rng.poisson(3, size=(200, 28)).astype(float)
    fc = np.full_like(actual, 3.0)
    k = np.ones(200)
    rates = [inventory.simulate(actual, fc, k, sl)["fill_rate"] for sl in (0.5, 0.8, 0.95, 0.99)]
    assert rates == sorted(rates)
    perfect = inventory.simulate(actual, actual, np.full(200, 1e-9), 0.5)
    assert perfect["fill_rate"] == pytest.approx(1.0)


def test_psi():
    rng = np.random.default_rng(0)
    a = rng.normal(size=5000)
    assert monitoring.psi(a, rng.normal(size=5000)) < 0.05
    assert monitoring.psi(a, rng.normal(1, 1, 5000)) > 0.25
    assert monitoring.status(0.3) == "alerte"


# --- service ------------------------------------------------------------------------
def test_service(run_artifacts):
    *_, out = run_artifacts
    s = ForecastService(out)
    item = s.list_series("CA_1", "FOODS", 1)[0]["item_id"]
    fc = s.forecast(item, "CA_1")
    assert len(fc["forecast"]) == 28 and len(fc["history"]) == 56
    st = s.stock(item, "CA_1", 0.95, on_hand=2)
    assert st["target_stock"] >= st["forecast_week"]
    assert st["order_quantity"] == max(0, st["target_stock"] - 2)
    with pytest.raises(SeriesNotFound):
        s.forecast("NOPE", "CA_1")
    with pytest.raises(FileNotFoundError):
        ForecastService(out / "missing")


# --- API ---------------------------------------------------------------------------
def _fake_fastapi():
    class HTTPException(Exception):
        def __init__(self, status_code, detail=None):
            self.status_code, self.detail = status_code, detail

    class FastAPI:
        def __init__(self, **kw):
            self.routes = {}

        def get(self, path, **kw):
            def deco(fn):
                self.routes[path] = (fn, kw.get("response_model"))
                return fn
            return deco

    mod = types.ModuleType("fastapi")
    mod.FastAPI, mod.HTTPException = FastAPI, HTTPException
    mod.Query = lambda default=None, **kw: default
    return mod


def test_api(run_artifacts, monkeypatch):
    *_, out = run_artifacts
    monkeypatch.setenv("ARTIFACTS_DIR", str(out))
    import m5.service as service_mod
    monkeypatch.setattr(service_mod, "DEFAULT_ARTIFACTS", out)
    sys.modules.pop("api.main", None)
    try:
        from fastapi.testclient import TestClient
        real = True
    except ImportError:
        monkeypatch.setitem(sys.modules, "fastapi", _fake_fastapi())
        real = False
    api = runpy.run_path(str(ROOT / "api" / "main.py"))
    item = ForecastService(out).list_series("CA_1", "FOODS", 1)[0]["item_id"]

    if real:
        client = TestClient(api["app"])
        assert client.get("/health").json()["status"] == "ok"
        r = client.get(f"/forecast/{item}/CA_1")
        assert r.status_code == 200 and len(r.json()["forecast"]) == 28
        assert client.get(f"/stock/{item}/CA_1", params={"service_level": 0.9}).status_code == 200
        assert client.get("/forecast/NOPE/CA_1").status_code == 404
        assert client.get("/stock/X/CA_1", params={"service_level": 2}).status_code == 422
    else:
        routes = api["app"].routes
        assert routes["/health"][0]()["status"] == "ok"
        fn, model = routes["/forecast/{item_id}/{store_id}"]
        model.model_validate(fn(item, "CA_1", 56))  # la réponse respecte le schéma Pydantic
        fn, model = routes["/stock/{item_id}/{store_id}"]
        model.model_validate(fn(item, "CA_1", 0.9, 0.0))
        with pytest.raises(Exception) as e:
            routes["/forecast/{item_id}/{store_id}"][0]("NOPE", "CA_1", 56)
        assert e.value.status_code == 404
        assert "summary" in routes["/metrics"][0]()


# --- dashboard -----------------------------------------------------------------------
class _FakeSt(types.ModuleType):
    """Substitut minimal de Streamlit : chaque widget renvoie sa valeur par défaut."""

    def __init__(self):
        super().__init__("streamlit")
        self.calls = []

    def __getattr__(self, name):
        def fn(*args, **kw):
            self.calls.append(name)
            if name == "selectbox":
                return args[1][0]
            if name in ("text_input",):
                return args[1] if len(args) > 1 else kw.get("value", "")
            if name == "slider":
                return args[3]
            if name == "number_input":
                return kw.get("value", 0.0)
            if name == "tabs":
                return [nullcontext() for _ in args[0]]
            if name == "columns":
                return [self] * args[0]
            if name in ("cache_resource", "cache_data"):
                return args[0] if args and callable(args[0]) else (lambda f: f)
            if name == "stop":
                raise SystemExit
            return None
        return fn


def test_dashboard(run_artifacts, monkeypatch):
    *_, out = run_artifacts
    monkeypatch.setenv("ARTIFACTS_DIR", str(out))
    import m5.service as service_mod
    monkeypatch.setattr(service_mod, "DEFAULT_ARTIFACTS", out)
    try:
        from streamlit.testing.v1 import AppTest
    except ImportError:
        fake = _FakeSt()
        monkeypatch.setitem(sys.modules, "streamlit", fake)
        runpy.run_path(str(ROOT / "dashboard" / "app.py"))
        assert "line_chart" in fake.calls and "dataframe" in fake.calls and "error" not in fake.calls
        return
    at = AppTest.from_file(str(ROOT / "dashboard" / "app.py"), default_timeout=60).run()
    assert not at.exception
