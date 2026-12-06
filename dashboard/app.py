"""Dashboard Streamlit : prévisions, stocks, performance du modèle, explicabilité, drift.

Lancement local :  streamlit run dashboard/app.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from m5.service import ForecastService  # noqa: E402

st.set_page_config(page_title="M5 Demand Forecasting", page_icon="📦", layout="wide")


@st.cache_resource
def get_service() -> ForecastService:
    return ForecastService()


try:
    svc = get_service()
except FileNotFoundError as e:
    st.error(str(e))
    st.stop()

st.title("📦 Prévision de la demande et recommandations de stock")
st.caption(f"{svc.metrics['n_series']:,} séries produit × magasin · dernier jour connu : "
           f"{svc.metrics['last_known_date']} · horizon : 28 jours".replace(",", " "))

tab_fc, tab_store, tab_perf, tab_shap, tab_drift = st.tabs(
    ["Produit", "Magasin", "Performance", "Explicabilité", "Drift"])

# --- Produit -----------------------------------------------------------------
with tab_fc:
    c1, c2, c3 = st.columns(3)
    store = c1.selectbox("Magasin", svc.stores())
    query = c2.text_input("Filtrer les produits", "FOODS_3")
    items = [s["item_id"] for s in svc.list_series(store, query, limit=500)]
    if not items:
        st.warning("Aucun produit ne correspond.")
        st.stop()
    item = c3.selectbox("Produit", items)

    fc = svc.forecast(item, store, history_days=84)
    hist = pd.DataFrame(fc["history"]).set_index("date")["units"].rename("ventes réelles")
    fut = pd.DataFrame(fc["forecast"]).set_index("date")["units"].rename("prévision")
    st.line_chart(pd.concat([hist, fut], axis=1))

    st.subheader("Recommandation de stock pour la semaine")
    s1, s2 = st.columns(2)
    level = s1.slider("Taux de service visé", 0.80, 0.99, 0.95, 0.01,
                      help="Probabilité de ne pas être en rupture sur la semaine.")
    on_hand = s2.number_input("Stock actuel en rayon (unités)", min_value=0.0, value=0.0, step=1.0)
    rec = svc.stock(item, store, level, on_hand)
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Demande prévue (7 j)", f"{rec['forecast_week']:.1f}")
    m2.metric("Stock de sécurité", f"{rec['safety_stock']:.1f}")
    m3.metric("Stock cible", f"{rec['target_stock']:.0f}")
    m4.metric("À commander", f"{rec['order_quantity']:.0f}")
    st.caption(f"Prix moyen : {fc['avg_price']:.2f} $ · valeur du stock cible : {rec['stock_value']:.2f} $")

# --- Magasin -----------------------------------------------------------------
with tab_store:
    store2 = st.selectbox("Magasin ", svc.stores(), key="store2")
    sf = svc.store_forecast(store2).set_index("date")
    st.line_chart(sf)
    st.metric("Volume prévu sur 28 jours", f"{sf['forecast'].sum():,.0f} unités".replace(",", " "))

# --- Performance ---------------------------------------------------------------
with tab_perf:
    st.subheader("Backtesting : LightGBM vs baselines")
    st.markdown("WRMSSE = métrique officielle M5 (plus bas = mieux). WAPE = erreur absolue / volume. "
                "`valid_3` sert au réglage, `test` n'a servi qu'à mesurer le score final.")
    st.dataframe(pd.DataFrame(svc.metrics["summary"]).set_index("model"))
    inv = svc.metrics.get("inventory")
    if inv:
        st.subheader("Impact sur les stocks (fenêtre de test)")
        st.json(inv)

# --- Explicabilité -------------------------------------------------------------
with tab_shap:
    imp = svc.shap_importance()
    if imp is None:
        st.info("Pas de fichier shap_importance.csv dans les artefacts.")
    else:
        st.markdown("Importance moyenne (|SHAP|) : quelles variables font bouger la prévision ?")
        st.bar_chart(imp.head(20).set_index("feature")["mean_abs_shap"])
        st.bar_chart(imp.groupby("group")["share"].sum().sort_values(ascending=False))

# --- Drift ---------------------------------------------------------------------
with tab_drift:
    drift = svc.drift()
    if drift is None:
        st.info("Pas de fichier drift_report.csv dans les artefacts.")
    else:
        st.markdown("PSI entre la période d'entraînement et la période récente : "
                    "< 0.1 stable · 0.1–0.25 à surveiller · > 0.25 drift.")
        n_alert = (drift["status"] == "alerte").sum()
        (st.error if n_alert else st.success)(f"{n_alert} variable(s) en alerte")
        st.dataframe(drift)
