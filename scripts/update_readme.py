"""Remplit la section « Résultats » du README à partir des artefacts du notebook 03.

Usage (après avoir décompressé m5_artifacts.zip à la racine du projet) :
    python scripts/update_readme.py
Copie aussi les figures dans reports/figures/ pour qu'elles s'affichent sur GitHub.
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
START, END = "<!-- RESULTS:START -->", "<!-- RESULTS:END -->"


def pct(x: float | None) -> str:
    return "n/a" if x is None else f"{x:.1%}"


def build_section(m: dict, figures: set[str]) -> str:
    summary = {r["model"]: r for r in m["summary"]}
    base = m.get("best_baseline") or m.get("reference_baseline")
    lgb, ref = summary["lightgbm"], summary.get(base, {})
    inv = m.get("inventory", {})
    ref_inv = inv.get("reference_baseline", base)
    lines = [
        "### En bref",
        "",
        f"- **WRMSSE sur le test : {lgb['test_wrmsse']:.3f}** pour LightGBM contre "
        f"{ref.get('test_wrmsse', float('nan')):.3f} pour la meilleure baseline (`{base}`), "
        f"soit **{pct(m.get('wrmsse_improvement_vs_best_baseline'))} d'erreur en moins**.",
        f"- WAPE au niveau produit × magasin : {pct(lgb.get('test_wape'))} (baseline : {pct(ref.get('test_wape'))}).",
    ]
    if "stock_value_reduction_at_fill_95" in inv:
        at98 = inv.get("stock_value_reduction_at_fill_98")
        lines.append(
            f"- **Stocks** : pour servir 95 % de la demande, il faut **{pct(inv['stock_value_reduction_at_fill_95'])} "
            f"de stock en moins** qu'avec la baseline `{ref_inv}`"
            + (f" ({pct(at98)} à 98 %)." if at98 is not None else "."))
    k1, k2 = "lightgbm_stockout_rate_at_95", f"{ref_inv}_stockout_rate_at_95"
    if k1 in inv and k2 in inv:
        lines.append(f"- Avec un objectif de service de 95 %, ruptures sur {pct(inv[k1])} des semaines-produits "
                     f"contre {pct(inv[k2])} avec `{ref_inv}`.")
    if m.get("shap_by_group"):
        groups = sorted(m["shap_by_group"].items(), key=lambda kv: -kv[1])
        lines.append("- **SHAP** : " + ", ".join(f"{g} {pct(v)}" for g, v in groups[:3]) + " de l'effet total.")
    alerts = m.get("drift_alerts")
    lines.append(f"- **Drift** : {'aucune variable en alerte' if not alerts else ', '.join(alerts) + ' en alerte'} (PSI).")
    lines += ["", "### Comparaison des modèles", "",
              "| Modèle | WRMSSE valid | WRMSSE test | WAPE test | Biais test |", "|---|---|---|---|---|"]
    for r in m["summary"]:
        name = f"**{r['model']}**" if r["model"] == "lightgbm" else r["model"]
        lines.append(f"| {name} | {r.get('valid_3_wrmsse', float('nan')):.3f} | {r.get('test_wrmsse', float('nan')):.3f} | "
                     f"{pct(r.get('test_wape'))} | {r.get('test_bias', float('nan')):+.1%} |")
    infos = m.get("train_infos", {})
    if "test" in infos:
        lines += ["", f"Entraînement : {infos['test'].get('best_iteration')} itérations, "
                      f"{infos['test'].get('minutes')} min par modèle (moteur : {infos['test'].get('backend')})."]
    figs = [("11_forecast_total", "Prévision des ventes totales"),
            ("09_lightgbm_vs_baselines", "LightGBM vs baselines"),
            ("12_inventory_frontier", "Stock nécessaire selon le taux de service"),
            ("13_shap_importance", "Importance SHAP"),
            ("10_wrmsse_by_level_lgbm", "Erreur par niveau de hiérarchie")]
    shown = [(f, t) for f, t in figs if f in figures]
    if shown:
        lines += [""]
        for f, t in shown:
            lines += [f"**{t}**", "", f"![{t}](reports/figures/{f}.png)", ""]
    return "\n".join(lines).rstrip() + "\n"


def main(artifacts: Path = ROOT / "artifacts") -> None:
    metrics_path = artifacts / "metrics.json"
    if not metrics_path.exists():
        sys.exit(f"{metrics_path} introuvable : décompresse d'abord m5_artifacts.zip à la racine du projet.")
    m = json.loads(metrics_path.read_text(encoding="utf-8"))

    fig_src, fig_dst = artifacts / "figures", ROOT / "reports" / "figures"
    figures = set()
    if fig_src.exists():
        fig_dst.mkdir(parents=True, exist_ok=True)
        for png in fig_src.glob("*.png"):
            shutil.copy(png, fig_dst / png.name)
            figures.add(png.stem)

    readme = ROOT / "README.md"
    text = readme.read_text(encoding="utf-8")
    if START not in text or END not in text:
        sys.exit("Marqueurs RESULTS absents du README.")
    before, rest = text.split(START, 1)
    _, after = rest.split(END, 1)
    readme.write_text(before + START + "\n" + build_section(m, figures) + END + after, encoding="utf-8")
    print(f"README mis à jour ({len(figures)} figures copiées dans reports/figures).")


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "artifacts")
