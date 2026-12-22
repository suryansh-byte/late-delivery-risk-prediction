"""streamlit run app.py   (run train.py first)"""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(page_title="Late Delivery Risk", layout="wide")


@st.cache_resource
def load_model():
    return joblib.load("model.joblib")


@st.cache_data
def load_data():
    # Real scored orders when run locally; synthetic demo rows on the public deployment.
    real = Path("scored_orders.csv").exists()
    orders = pd.read_csv("scored_orders.csv" if real else "demo_orders.csv")
    return orders, pd.read_csv("metrics.csv"), pd.read_csv("importance.csv"), real


bundle = load_model()
orders, metrics, importance, real = load_data()

st.sidebar.header("Filters")
view = orders
for label, col in [("Shipping mode", "Shipping Mode"), ("Market", "Market"),
                   ("Region", "Order Region"), ("Customer segment", "Customer Segment")]:
    chosen = st.sidebar.multiselect(label, sorted(orders[col].astype(str).unique()))
    if chosen:
        view = view[view[col].astype(str).isin(chosen)]
low, high = st.sidebar.slider("Risk thresholds (medium from, high from)", 0.0, 1.0, (0.4, 0.7), 0.05)


def category(p):
    return np.select([p >= high, p >= low], ["High", "Medium"], "Low")


view = view.assign(risk_category=category(view["late_probability"]))
st.title("Late Delivery Risk")
st.caption(f"Model: {bundle['best']}. " + ("Scores are for held-out test rows." if real else
           "Demo mode: these order rows are synthetic, not real APL Logistics records."))
if view.empty:
    st.warning("No orders match these filters.")
    st.stop()

overview, single, regions, actions = st.tabs(
    ["Risk overview", "Order prediction", "Region and mode", "Action panel"])

with overview:
    a, b, c = st.columns(3)
    a.metric("Order items", f"{len(view):,}")
    b.metric("High risk", f"{(view.risk_category == 'High').sum():,}")
    c.metric("Average late probability", f"{view.late_probability.mean():.1%}")
    st.plotly_chart(px.histogram(view, x="late_probability", nbins=40, color="risk_category"))
    st.subheader("Model comparison (all test rows)")
    st.dataframe(metrics, hide_index=True)

with single:
    row_no = st.number_input("Row in filtered list", 0, len(view) - 1, 0)
    row = view.iloc[[int(row_no)]]
    features = bundle["features"]
    X = row[features]
    p = bundle["model"].predict_proba(X)[0, 1]
    st.metric("Late probability", f"{p:.1%}", str(category(p)), delta_color="off")
    # Swap one factor at a time for a typical value and see how the score moves.
    effects = []
    # These four all encode the shipping mode, so they are changed together.
    mode = ["Shipping Mode", "Days for shipment (scheduled)", "express_mode", "shipping_pressure"]
    groups = {"Shipping mode": mode, **{f: [f] for f in features if f not in mode}}
    for name, cols_ in groups.items():
        alt = X.copy()
        for f in cols_:
            alt[f] = bundle["typical"][f]
        if name == "Shipping mode":
            alt["shipping_pressure"] = alt["Order Item Quantity"] / (alt["Days for shipment (scheduled)"] + 1)
        effects.append((name, str(X[cols_[0]].iloc[0]),
                        p - bundle["model"].predict_proba(alt)[0, 1]))
    effects = pd.DataFrame(effects, columns=["factor", "value", "effect_on_risk"])
    effects = effects.reindex(effects.effect_on_risk.abs().sort_values(ascending=False).index).head(8)
    st.write("Key contributing factors (positive raises risk, compared with a typical order)")
    st.plotly_chart(px.bar(effects, x="effect_on_risk", y="factor", orientation="h",
                           hover_data=["value"]))
    st.write("Overall feature importance")
    st.plotly_chart(px.bar(importance.head(12), x="auc_drop", y="feature", orientation="h"))

with regions:
    heat = view.pivot_table(index="Order Region", columns="Shipping Mode",
                            values="late_probability", aggfunc="mean")
    st.plotly_chart(px.imshow(heat, text_auto=".0%", aspect="auto", height=650))
    by_mode = view.groupby("Shipping Mode", as_index=False).late_probability.mean()
    st.plotly_chart(px.bar(by_mode, x="Shipping Mode", y="late_probability"))

with actions:
    queue = view[view.risk_category == "High"].sort_values(
        ["late_probability", "Sales"], ascending=False)
    cols = [c for c in ["Order Id", "late_probability", "Shipping Mode", "Order Region",
                        "Customer Segment", "Product Name", "Sales"] if c in queue]
    st.write(f"{len(queue):,} items need attention, highest risk first.")
    st.dataframe(queue[cols].head(500), hide_index=True)
    st.download_button("Download full queue", queue[cols].to_csv(index=False), "high_risk.csv")
