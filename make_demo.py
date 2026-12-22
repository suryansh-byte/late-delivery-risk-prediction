"""Builds demo_orders.csv: synthetic rows for the public dashboard. Run after train.py.
Columns are shuffled independently, so no row is a real order. The three columns that
describe the shipping mode are kept together."""
import joblib
import numpy as np
import pandas as pd

bundle = joblib.load("model.joblib")
src = pd.read_csv("scored_orders.csv")
rng = np.random.default_rng(42)
n = 3000
mode = ["Shipping Mode", "Days for shipment (scheduled)", "express_mode"]
demo = src[mode].iloc[rng.integers(0, len(src), n)].reset_index(drop=True)
for col in bundle["features"]:
    if col not in mode:
        demo[col] = src[col].to_numpy()[rng.integers(0, len(src), n)]
qty = demo["Order Item Quantity"]
demo["shipping_pressure"] = qty / (demo["Days for shipment (scheduled)"] + 1)
demo["order_complexity"] = qty * (1 + demo["Order Item Discount Rate"])
demo["late_probability"] = bundle["model"].predict_proba(demo[bundle["features"]])[:, 1]
demo.to_csv("demo_orders.csv", index=False)
print(len(demo), "synthetic rows")
