import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from m5 import backtest, baselines, data, metrics  # noqa: E402


@pytest.fixture(scope="module")
def m5_fake(tmp_path_factory):
    spec = importlib.util.spec_from_file_location("make_fake_data", ROOT / "scripts" / "make_fake_data.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    out = tmp_path_factory.mktemp("raw")
    mod.main(out, items_per_dept=2, seed=1)
    return data.load_sales(out), data.load_calendar(out), data.load_prices(out)


def test_aggregation_matrix_levels(m5_fake):
    sales, _, _ = m5_fake
    S, meta = metrics.build_aggregation_matrix(sales[backtest.ID_COLS])
    assert meta["level"].nunique() == 12
    # chaque niveau couvre chaque série exactement une fois
    for level in meta["level"].unique():
        rows = (meta["level"] == level).to_numpy()
        assert np.allclose(np.asarray(S[rows].sum(axis=0)).ravel(), 1)
    # niveau 12 = une ligne par série
    assert (meta["level"] == "12_item_store").sum() == len(sales)


def test_wrmsse_perfect_forecast_is_zero_and_weights_sum_to_one(m5_fake):
    sales, _, _ = m5_fake
    Y = sales[data.day_columns(sales)].to_numpy(np.float32)
    train, actual = Y[:, :-28], Y[:, -28:]
    ev = metrics.WRMSSEEvaluator.from_train(sales[backtest.ID_COLS], train, train[:, -28:].sum(axis=1) + 1)
    assert ev.score(actual, actual) == pytest.approx(0.0)
    assert ev.weight.sum() == pytest.approx(1.0)
    assert ev.score(actual, np.zeros_like(actual)) > 0.5


def test_baselines_shapes_and_values():
    rng = np.random.default_rng(0)
    train = rng.poisson(2, size=(50, 200)).astype(np.float32)
    for name, fn in baselines.BASELINES.items():
        fc = fn(train, 28)
        assert fc.shape == (50, 28), name
        assert np.isfinite(fc).all() and (fc >= 0).all(), name
    # naïf saisonnier : répète la dernière semaine
    assert np.array_equal(baselines.seasonal_naive(train, 14), np.tile(train[:, -7:], 2))
    # Croston sur une demande constante = (1 - alpha/2) * niveau
    const = np.full((3, 100), 5.0)
    assert np.allclose(baselines.croston_sba(const, 7, alpha=0.1), 0.95 * 5)


def test_make_folds():
    folds = backtest.make_folds(1941)
    assert [f.name for f in folds] == ["valid_1", "valid_2", "valid_3", "test"]
    assert folds[-1].window == (1914, 1941)
    assert folds[2].window == (1886, 1913)


def test_price_matrix_matches_prices(m5_fake):
    sales, cal, prices = m5_fake
    days = data.day_columns(sales)[-28:]
    pm = backtest.price_matrix(sales, cal, prices, days)
    assert pm.shape == (len(sales), 28)
    wk = cal.set_index("d").loc[days[0], "wm_yr_wk"]
    row = sales.iloc[0]
    expected = prices[(prices.store_id == row.store_id) & (prices.item_id == row.item_id) & (prices.wm_yr_wk == wk)]
    assert pm[0, 0] == pytest.approx(float(expected.sell_price.iloc[0]))


def test_run_backtest_end_to_end(m5_fake):
    sales, cal, prices = m5_fake
    models = {k: baselines.BASELINES[k] for k in ["seasonal_naive", "moving_average_28"]}
    results, by_level, fcs = backtest.run_backtest(sales, cal, prices, models)
    assert len(results) == 4 * 2
    assert results["wrmsse"].between(0, 10).all()
    # la somme des contributions par niveau / 12 redonne la WRMSSE
    lv = by_level.groupby(["fold", "model"])["wrmsse"].sum() / 12
    merged = results.set_index(["fold", "model"])["wrmsse"]
    assert np.allclose(lv.loc[merged.index], merged)
    summary = backtest.summarize(results)
    assert {"valid_wrmsse", "test_wrmsse"} <= set(summary.columns)
    assert isinstance(fcs["test"]["seasonal_naive"], np.ndarray)
