"""Génère un petit jeu de données au format exact de M5.

Sert aux tests et à faire tourner le code sans télécharger les vraies données
(qui ne doivent pas être redistribuées). Usage :
    python scripts/make_fake_data.py --out data/raw --items-per-dept 5
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

N_DAYS_CAL = 1969  # calendar.csv couvre d_1..d_1969
N_DAYS_SALES = 1941  # sales_train_evaluation.csv couvre d_1..d_1941
START = "2011-01-29"
STORES = {"CA": ["CA_1", "CA_2", "CA_3", "CA_4"], "TX": ["TX_1", "TX_2", "TX_3"], "WI": ["WI_1", "WI_2", "WI_3"]}
DEPTS = {"HOBBIES": 2, "HOUSEHOLD": 2, "FOODS": 3}
EVENTS = {
    "12-25": ("Christmas", "National"),
    "07-04": ("IndependenceDay", "National"),
    "02-14": ("ValentinesDay", "Cultural"),
    "10-31": ("Halloween", "Cultural"),
    "11-24": ("Thanksgiving", "National"),
}


def make_calendar() -> pd.DataFrame:
    dates = pd.date_range(START, periods=N_DAYS_CAL, freq="D")
    cal = pd.DataFrame({"date": dates})
    # La semaine Walmart commence le samedi : wday 1 = samedi
    cal["weekday"] = cal["date"].dt.day_name()
    cal["wday"] = ((cal["date"].dt.dayofweek + 2) % 7) + 1
    cal["month"] = cal["date"].dt.month
    cal["year"] = cal["date"].dt.year
    cal["wm_yr_wk"] = 11101 + (np.arange(N_DAYS_CAL) // 7)
    cal["d"] = [f"d_{i}" for i in range(1, N_DAYS_CAL + 1)]
    md = cal["date"].dt.strftime("%m-%d")
    cal["event_name_1"] = md.map(lambda x: EVENTS.get(x, (None, None))[0])
    cal["event_type_1"] = md.map(lambda x: EVENTS.get(x, (None, None))[1])
    cal["event_name_2"] = None
    cal["event_type_2"] = None
    dom = cal["date"].dt.day
    cal["snap_CA"] = dom.between(1, 10).astype(int)
    cal["snap_TX"] = dom.isin([1, 3, 5, 6, 7, 9, 11, 12, 13, 15]).astype(int)
    cal["snap_WI"] = dom.isin([2, 3, 5, 6, 8, 9, 11, 12, 14, 15]).astype(int)
    cal["date"] = cal["date"].dt.strftime("%Y-%m-%d")
    cols = ["date", "wm_yr_wk", "weekday", "wday", "month", "year", "d",
            "event_name_1", "event_type_1", "event_name_2", "event_type_2",
            "snap_CA", "snap_TX", "snap_WI"]
    return cal[cols]


def make_sales_and_prices(cal: pd.DataFrame, items_per_dept: int, seed: int):
    rng = np.random.default_rng(seed)
    dates = pd.to_datetime(cal["date"].iloc[:N_DAYS_SALES])
    t = np.arange(N_DAYS_SALES)
    dow = dates.dt.dayofweek.to_numpy()
    weekly = np.where(dow >= 5, 1.35, 1.0)  # week-end plus fort
    yearly = 1 + 0.1 * np.sin(2 * np.pi * t / 365.25)
    christmas = (dates.dt.strftime("%m-%d") == "12-25").to_numpy()
    weeks = cal["wm_yr_wk"].iloc[:N_DAYS_SALES].to_numpy()
    all_weeks = np.unique(cal["wm_yr_wk"].to_numpy())

    sales_rows, price_rows = [], []
    for cat, n_dept in DEPTS.items():
        for dept_n in range(1, n_dept + 1):
            dept = f"{cat}_{dept_n}"
            for i in range(1, items_per_dept + 1):
                item = f"{dept}_{i:03d}"
                base_price = rng.uniform(1, 20)
                level = rng.lognormal(mean=-0.3 if cat != "FOODS" else 0.6, sigma=1.0)
                launch = int(rng.choice([0, 0, 0, rng.integers(100, 1500)]))
                for state, stores in STORES.items():
                    snap = cal[f"snap_{state}"].iloc[:N_DAYS_SALES].to_numpy()
                    for store in stores:
                        lam = level * rng.uniform(0.6, 1.4) * weekly * yearly * (1 + 0.0002 * t)
                        if cat == "FOODS":
                            lam = lam * np.where(snap == 1, 1.25, 1.0)
                        y = rng.poisson(lam)
                        y[:launch] = 0
                        y[christmas] = 0
                        sales_rows.append([f"{item}_{store}_evaluation", item, dept, cat, store, state, *y])
                        first_wk = weeks[launch]
                        price = base_price
                        for wk in all_weeks[all_weeks >= first_wk]:
                            if rng.random() < 0.02:
                                price = round(base_price * rng.choice([0.8, 0.9, 1.0, 1.1]), 2)
                            price_rows.append([store, item, int(wk), price])

    day_cols = [f"d_{i}" for i in range(1, N_DAYS_SALES + 1)]
    sales = pd.DataFrame(sales_rows, columns=["id", "item_id", "dept_id", "cat_id", "store_id", "state_id", *day_cols])
    prices = pd.DataFrame(price_rows, columns=["store_id", "item_id", "wm_yr_wk", "sell_price"])
    return sales, prices


def main(out: Path, items_per_dept: int = 5, seed: int = 42) -> None:
    out.mkdir(parents=True, exist_ok=True)
    cal = make_calendar()
    sales, prices = make_sales_and_prices(cal, items_per_dept, seed)
    cal.to_csv(out / "calendar.csv", index=False)
    sales.to_csv(out / "sales_train_evaluation.csv", index=False)
    prices.to_csv(out / "sell_prices.csv", index=False)
    print(f"{len(sales)} séries, {len(prices)} prix -> {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("data/raw"))
    parser.add_argument("--items-per-dept", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    main(args.out, args.items_per_dept, args.seed)
