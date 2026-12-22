"""Draws every figure in outputs/figures.  Usage: python analysis.py APL_Logistics.csv  (run train.py first)"""
import json, sys
from pathlib import Path
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import confusion_matrix, precision_recall_curve, roc_auc_score, roc_curve

from train import TARGET, load

OUT = Path("outputs/figures")
BLUE, ORANGE, GREY = "#2563eb", "#ea580c", "#9ca3af"
ORDER = ["First Class", "Second Class", "Same Day", "Standard Class"]
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "font.size": 10})


def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / name, dpi=150)
    plt.close(fig)


def main(path):
    OUT.mkdir(parents=True, exist_ok=True)
    raw = load(path)
    df = raw[raw["Delivery Status"] != "Shipping canceled"]
    overall = df[TARGET].mean()

    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4))
    status = raw["Delivery Status"].value_counts()
    a.barh(status.index[::-1], status.values[::-1], color=BLUE)
    a.set_title("Delivery status (all order items)")
    counts = df[TARGET].value_counts().sort_index()
    b.pie(counts, labels=["On time", "Late"], autopct="%.1f%%", colors=[BLUE, ORANGE],
          wedgeprops={"width": 0.4}, startangle=90)
    b.set_title("Shipped items")
    save(fig, "01_overview.png")

    mode = df.groupby("Shipping Mode").agg(
        items=(TARGET, "size"), late_rate=(TARGET, "mean"),
        promised=("Days for shipment (scheduled)", "mean"),
        actual=("Days for shipping (real)", "mean")).loc[ORDER]
    fig, ax = plt.subplots(figsize=(8, 4))
    bars = ax.bar(ORDER, mode.late_rate * 100, color=ORANGE)
    ax.bar_label(bars, fmt="%.1f%%")
    ax.axhline(overall * 100, ls="--", color=GREY, label=f"Overall {overall:.1%}")
    ax.set(title="Late delivery rate by shipping mode", ylabel="% late", ylim=(0, 112))
    ax.legend(frameon=False)
    save(fig, "02_late_rate_by_mode.png")

    x = np.arange(len(ORDER))
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar_label(ax.bar(x - 0.2, mode.promised, 0.4, label="Promised", color=BLUE), fmt="%.1f")
    ax.bar_label(ax.bar(x + 0.2, mode.actual, 0.4, label="Actual average", color=ORANGE), fmt="%.1f")
    ax.set_xticks(x, ORDER)
    ax.set(title="Promised vs actual shipping days", ylabel="Days")
    ax.legend(frameon=False)
    save(fig, "03_promised_vs_actual.png")

    fig, axes = plt.subplots(1, 3, figsize=(14, 6))
    for ax, col in zip(axes, ["Market", "Customer Segment", "Order Region"]):
        rate = df.groupby(col)[TARGET].mean().sort_values() * 100
        ax.barh(rate.index, rate.values, color=BLUE)
        ax.axvline(overall * 100, ls="--", color=GREY)
        ax.set(title=f"Late rate by {col.lower()}", xlim=(0, 100), xlabel="% late")
    save(fig, "04_market_segment_region.png")

    preds = pd.read_csv("test_predictions.csv")
    y = preds.pop("actual")
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.5))
    for name, p in preds.items():
        fpr, tpr, _ = roc_curve(y, p)
        a.plot(fpr, tpr, label=f"{name} ({roc_auc_score(y, p):.3f})")
        precision, recall, _ = precision_recall_curve(y, p)
        b.plot(recall, precision, label=name)
    a.plot([0, 1], [0, 1], ls="--", color=GREY)
    a.set(title="ROC curves (AUC)", xlabel="False positive rate", ylabel="True positive rate")
    b.set(title="Precision-recall curves", xlabel="Recall", ylabel="Precision")
    a.legend(frameon=False, fontsize=8)
    b.legend(frameon=False, fontsize=8)
    save(fig, "05_roc_pr_curves.png")

    fig, axes = plt.subplots(1, len(preds.columns), figsize=(14, 3.6))
    for ax, (name, p) in zip(axes, preds.items()):
        cm = confusion_matrix(y, p >= 0.5)
        ax.imshow(cm, cmap="Blues")
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{cm[i, j]:,}", ha="center", va="center",
                        color="white" if cm[i, j] > cm.max() / 2 else "black")
        ax.set_xticks([0, 1], ["On time", "Late"])
        ax.set_yticks([0, 1], ["On time", "Late"])
        ax.set(title=name, xlabel="Predicted", ylabel="Actual")
    save(fig, "06_confusion_matrices.png")

    fig, ax = plt.subplots(figsize=(6, 5))
    for name, p in preds.items():
        true, mean = calibration_curve(y, p, n_bins=10, strategy="quantile")
        ax.plot(mean, true, marker="o", label=name)
    ax.plot([0, 1], [0, 1], ls="--", color=GREY)
    ax.set(title="Calibration", xlabel="Predicted probability", ylabel="Observed late rate")
    ax.legend(frameon=False, fontsize=8)
    save(fig, "07_calibration.png")

    bundle = joblib.load("model.joblib")
    scored = pd.read_csv("scored_orders.csv")
    X, actual, model = scored[bundle["features"]], scored[TARGET], bundle["model"]
    ship = ["Shipping Mode", "Days for shipment (scheduled)", "express_mode", "shipping_pressure"]
    geo = ["Market", "Order Region", "Order Country", "Order State", "Order City", "Latitude",
           "Longitude", "Customer City", "Customer State", "Customer Country"]
    groups = {"Shipping mode and promised days": ship, "Geography": geo,
              "Everything else": [f for f in X if f not in ship + geo]}
    base = roc_auc_score(actual, model.predict_proba(X)[:, 1])
    rng = np.random.default_rng(0)
    drop = {}
    for name, cols in groups.items():
        shuffled = X.copy()
        shuffled[cols] = X[cols].iloc[rng.permutation(len(X))].to_numpy()
        drop[name] = base - roc_auc_score(actual, model.predict_proba(shuffled)[:, 1])
    fig, ax = plt.subplots(figsize=(8, 3))
    ax.bar_label(ax.barh(list(drop)[::-1], list(drop.values())[::-1], color=BLUE), fmt="%.3f", padding=3)
    ax.set(title=f"What the {bundle['best']} model relies on", xlabel="Fall in ROC-AUC when shuffled",
           xlim=(0, max(drop.values()) * 1.15))
    save(fig, "08_feature_groups.png")

    p = scored["late_probability"]
    bands = {"Low (<0.40)": p < 0.4, "Medium (0.40-0.70)": (p >= 0.4) & (p < 0.7), "High (0.70+)": p >= 0.7}
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4))
    a.hist(p, bins=40, color=BLUE)
    for t in (0.4, 0.7):
        a.axvline(t, ls="--", color=GREY)
    a.set(title="Predicted late probability (test items)", xlabel="Probability", ylabel="Items")
    b.bar_label(b.bar(list(bands), [actual[m].mean() * 100 for m in bands.values()], color=ORANGE), fmt="%.1f%%")
    b.set(title="Actual late rate by risk category", ylabel="% late", ylim=(0, 100))
    save(fig, "09_risk_categories.png")

    results = {"rows": len(raw), "shipped": len(df), "late_rate": overall,
               "by_mode": mode.to_dict(orient="index"), "auc_drop": drop,
               "bands": {k: {"share": m.mean(), "late_rate": actual[m].mean()} for k, m in bands.items()}}
    Path("outputs/results.json").write_text(json.dumps(results, indent=2, default=float))
    print(json.dumps(results, default=float))


if __name__ == "__main__":
    main(sys.argv[1])
