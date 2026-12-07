"""Recalcule l'analyse des stocks et redessine la figure 12 à partir des artefacts existants.

Pas besoin de ré-entraîner : tout est dans artifacts/backtest.npz.
Usage : python scripts/plot_inventory.py   (puis python scripts/update_readme.py)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from m5 import data, inventory  # noqa: E402


def main(art: Path = ROOT / "artifacts") -> None:
    b = np.load(art / "backtest.npz")
    series = data.load_frame(art / "series")
    m = json.loads((art / "metrics.json").read_text(encoding="utf-8"))
    ref = m.get("inventory", {}).get("reference_baseline") or m.get("reference_baseline", "baseline")

    groups = (series["store_id"].astype(str) + "_" + series["dept_id"].astype(str)).to_numpy()
    price = b["test_price"].mean(axis=1)
    ks = {"lightgbm": inventory.calibrate_k(b["valid_actual"], b["valid_lightgbm"], groups),
          ref: inventory.calibrate_k(b["valid_actual"], b["valid_baseline"], groups)}
    fcs = {"lightgbm": b["test_lightgbm"], ref: b["test_baseline"]}
    front = inventory.frontier(b["test_actual"], fcs, ks, price)
    front.to_csv(art / "inventory_frontier.csv", index=False)

    inv = {"reference_baseline": ref}
    for fr in (0.95, 0.97):
        need = inventory.stock_needed_at(front, fr)
        if not np.isnan(need.get("lightgbm", np.nan)) and not np.isnan(need.get(ref, np.nan)):
            inv[f"stock_value_reduction_at_fill_{int(fr * 100)}"] = round(1 - need["lightgbm"] / need[ref], 4)
    at95 = front[np.isclose(front["service_level_target"], 0.95)].set_index("model")
    for n in ("lightgbm", ref):
        inv[f"{n}_stockout_rate_at_95"] = round(float(at95.loc[n, "stockout_rate"]), 4)
        inv[f"{n}_lost_sales_value_at_95"] = round(float(at95.loc[n, "lost_sales_value"]), 2)
        inv[f"{n}_leftover_value_at_95"] = round(float(at95.loc[n, "leftover_value"]), 2)
    m["inventory"] = inv
    (art / "metrics.json").write_text(json.dumps(m, indent=1, ensure_ascii=False), encoding="utf-8")

    fig, ax = plt.subplots(figsize=(10, 5))
    for name, g in front.groupby("model"):
        g = g.sort_values("stock_value")
        ax.plot(g["stock_value"] / 1e6, g["fill_rate"] * 100, marker="o", label=name)
    if "stock_value_reduction_at_fill_95" in inv:
        need = inventory.stock_needed_at(front, 0.95) / 1e6
        y0 = ax.get_ylim()[0]
        ax.axhline(95, color="grey", lw=0.8, ls=":")
        ax.vlines(list(need.values), y0, 95, color="grey", lw=0.8, ls=":")
        ax.set_ylim(bottom=y0)
        ax.annotate(f"−{inv['stock_value_reduction_at_fill_95']:.1%} de stock\npour servir 95 % de la demande",
                    xy=(need["lightgbm"], 95), xytext=(0.45, 0.3), textcoords="axes fraction",
                    arrowprops={"arrowstyle": "->", "color": "grey"}, fontsize=11)
    ax.set(title="Stock nécessaire pour un taux de service donné (fenêtre de test)",
           xlabel="valeur du stock cible (M$, cumulée sur 4 semaines)", ylabel="demande servie (%)")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="lower right")
    plt.tight_layout()
    for d in (ROOT / "reports" / "figures", art / "figures"):
        d.mkdir(parents=True, exist_ok=True)
        plt.savefig(d / "12_inventory_frontier.png", dpi=150)
    print(json.dumps(inv, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "artifacts")
