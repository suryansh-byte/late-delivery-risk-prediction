"""Train late-delivery risk models.  Usage: python train.py APL_Logistics.csv  (.zip also works)"""
import sys, json
import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.frozen import FrozenEstimator
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (roc_auc_score, precision_score, recall_score,
                             f1_score, confusion_matrix, brier_score_loss, average_precision_score)
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, TargetEncoder
from xgboost import XGBClassifier

TARGET = "Late_delivery_risk"
# Only things assumed known BEFORE dispatch. Real shipping days, Delivery Status and
# Order Status are deliberately absent: they reveal the outcome.
NUM = ["Days for shipment (scheduled)", "Benefit per order", "Sales per customer",
       "Latitude", "Longitude", "Order Item Discount", "Order Item Discount Rate",
       "Order Item Product Price", "Order Item Profit Ratio", "Order Item Quantity",
       "Sales", "Order Item Total", "Order Profit Per Order", "Product Price"]
LOW_CARD = ["Type", "Shipping Mode", "Customer Segment", "Market", "Department Name",
            "Customer Country"]
HIGH_CARD = ["Category Name", "Order Region", "Order Country", "Order State",
             "Order City", "Customer State", "Customer City", "Product Name"]
ENGINEERED = ["shipping_pressure", "express_mode", "order_complexity"]


def load(path):
    try:
        df = pd.read_csv(path, encoding="utf-8")
    except UnicodeDecodeError:
        df = pd.read_csv(path, encoding="latin-1")
    df.columns = df.columns.str.strip()
    return df


def add_features(df):
    df = df.copy()
    qty = df["Order Item Quantity"]
    df["shipping_pressure"] = qty / (df["Days for shipment (scheduled)"] + 1)
    df["express_mode"] = (df["Shipping Mode"] != "Standard Class").astype(int)
    df["order_complexity"] = qty * (1 + df["Order Item Discount Rate"])
    return df


def build(model):
    # TargetEncoder is cross-fitted on training data only; on region/city columns it
    # acts as the "regional congestion" indicator without leaking test outcomes.
    pre = ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")),
                          ("sc", StandardScaler())]), NUM + ENGINEERED),
        ("low", OneHotEncoder(handle_unknown="ignore", sparse_output=False), LOW_CARD),
        ("high", TargetEncoder(target_type="binary", random_state=42), HIGH_CARD),
    ])
    return Pipeline([("pre", pre), ("model", model)])


def evaluate(y, p):
    pred = (p >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return dict(roc_auc=roc_auc_score(y, p), pr_auc=average_precision_score(y, p),
                brier=brier_score_loss(y, p), precision=precision_score(y, pred, zero_division=0),
                recall=recall_score(y, pred), f1=f1_score(y, pred),
                tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp))


def main(path):
    raw = load(path).dropna(subset=[TARGET])
    # Cancelled shipments never leave, so "on time or late" does not apply to them.
    raw = raw[raw["Delivery Status"] != "Shipping canceled"].reset_index(drop=True)
    df = add_features(raw)
    for c in LOW_CARD + HIGH_CARD:
        df[c] = df[c].fillna("Unknown").astype(str)
    X, y = df[NUM + ENGINEERED + LOW_CARD + HIGH_CARD], df[TARGET].astype(int)

    # Keep all rows of one order / customer on the same side of each split.
    group_col = next(c for c in ["Order Id", "Order Customer Id", "Customer Id"] if c in df)
    groups = df[group_col]
    split = lambda idx, size: next(GroupShuffleSplit(1, test_size=size, random_state=42)
                                   .split(idx, groups=groups.iloc[idx]))
    everything = np.arange(len(df))
    a, b = split(everything, 0.2)
    dev, test = everything[a], everything[b]
    a, b = split(dev, 0.25)
    train, val = dev[a], dev[b]

    pos_weight = (y.iloc[train] == 0).sum() / max((y.iloc[train] == 1).sum(), 1)
    models = {
        "Logistic Regression": LogisticRegression(max_iter=2000, class_weight="balanced"),
        "Random Forest": RandomForestClassifier(n_estimators=150, max_depth=16,
                                                min_samples_leaf=10, class_weight="balanced",
                                                n_jobs=-1, random_state=42),
        "XGBoost": XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.05,
                                 subsample=0.8, colsample_bytree=0.8,
                                 scale_pos_weight=pos_weight, n_jobs=-1, random_state=42),
    }
    rows, fitted = [], {}
    # Baseline: the historical late rate of each shipping mode, nothing else.
    rate = y.iloc[train].groupby(X["Shipping Mode"].iloc[train]).mean()
    mode_p = lambda idx: X["Shipping Mode"].iloc[idx].map(rate).to_numpy()
    rows.append({"model": "Baseline (shipping mode only)",
                 "val_roc_auc": roc_auc_score(y.iloc[val], mode_p(val)),
                 **evaluate(y.iloc[test], mode_p(test))})
    probs = {"actual": y.iloc[test].to_numpy(), "Shipping mode rule": mode_p(test)}
    for name, m in models.items():
        base = build(m).fit(X.iloc[train], y.iloc[train])
        # Class weights distort probabilities; calibrate them on the validation rows.
        fitted[name] = CalibratedClassifierCV(FrozenEstimator(base), method="isotonic") \
            .fit(X.iloc[val], y.iloc[val])
        probs[name] = fitted[name].predict_proba(X.iloc[test])[:, 1]
        row = {"model": name,
               "val_roc_auc": roc_auc_score(y.iloc[val], fitted[name].predict_proba(X.iloc[val])[:, 1])}
        row.update(evaluate(y.iloc[test], fitted[name].predict_proba(X.iloc[test])[:, 1]))
        rows.append(row)
        print(row)
    metrics = pd.DataFrame(rows)
    best = metrics[metrics.model.isin(fitted)].set_index("model").val_roc_auc.idxmax()  # chosen on validation, not test
    model = fitted[best]

    sample = test[: min(len(test), 3000)]
    imp = permutation_importance(model, X.iloc[sample], y.iloc[sample], scoring="roc_auc",
                                 n_repeats=3, random_state=42, n_jobs=1)
    pd.DataFrame({"feature": X.columns, "auc_drop": imp.importances_mean}) \
        .sort_values("auc_drop", ascending=False).to_csv("importance.csv", index=False)

    typical = {c: (X.iloc[train][c].median() if c in NUM + ENGINEERED
                   else X.iloc[train][c].mode()[0]) for c in X.columns}
    scored = df.iloc[test].copy()
    scored["late_probability"] = model.predict_proba(X.iloc[test])[:, 1]
    scored.drop(columns=["Customer Fname", "Customer Lname", "Customer Street"],
                errors="ignore").to_csv("scored_orders.csv", index=False)
    metrics.to_csv("metrics.csv", index=False)
    pd.DataFrame(probs).to_csv("test_predictions.csv", index=False)
    joblib.dump({"model": model, "features": list(X.columns), "typical": typical,
                 "best": best}, "model.joblib", compress=3)
    print(json.dumps({"best_model": best, "rows": len(df), "late_rate": float(y.mean())}))


if __name__ == "__main__":
    main(sys.argv[1])
