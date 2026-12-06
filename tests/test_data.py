import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from m5 import data, eda  # noqa: E402


@pytest.fixture(scope="session")
def fake_dir(tmp_path_factory):
    spec = importlib.util.spec_from_file_location("make_fake_data", ROOT / "scripts" / "make_fake_data.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    out = tmp_path_factory.mktemp("raw")
    mod.main(out, items_per_dept=2, seed=0)
    return out


def test_load_shapes_and_dtypes(fake_dir):
    cal = data.load_calendar(fake_dir)
    sales = data.load_sales(fake_dir)
    prices = data.load_prices(fake_dir)
    assert len(cal) == 1969
    assert len(data.day_columns(sales)) == 1941
    assert str(sales["d_1"].dtype) == "int16"
    assert str(sales["store_id"].dtype) == "category"
    assert prices["sell_price"].dtype.name == "float32"


def test_to_long(fake_dir):
    cal = data.load_calendar(fake_dir)
    sales = data.load_sales(fake_dir)
    prices = data.load_prices(fake_dir)
    long = data.to_long(sales, cal, prices, last_n_days=100)
    assert long["d_num"].min() >= 1942 - 100
    assert long["sell_price"].notna().all()
    assert set(long["snap"].unique()) <= {0, 1}
    assert str(long["store_id"].dtype) == "category"
    # pas de doublon série x jour
    assert not long.duplicated(["id", "d_num"]).any()

    full = data.to_long(sales, cal, prices, last_n_days=100, drop_pre_release=False)
    assert len(full) == len(sales) * 100
    assert len(long) <= len(full)


def test_demand_profile(fake_dir):
    sales = data.load_sales(fake_dir)
    prof = eda.demand_profile(sales)
    assert len(prof) == len(sales)
    assert set(prof["profile"]) <= {"smooth", "erratic", "intermittent", "lumpy", "no_sales"}


def test_save_and_load_roundtrip(fake_dir, tmp_path):
    cal = data.load_calendar(fake_dir)
    out = data.save_frame(cal, tmp_path / "cal")
    back = data.load_frame(tmp_path / "cal")
    assert out.exists()
    assert len(back) == len(cal)
