# Late Delivery Risk Prediction in Global Supply Chain Operations

> Predicts late delivery risk before dispatch using 180K APL Logistics order records. Compares Logistic Regression, Random Forest and XGBoost against a shipping-mode baseline, with leakage control and probability calibration. Includes a Streamlit dashboard for risk scores, region and mode analysis, and a priority action list.

![Late delivery rate by shipping mode](outputs/figures/02_late_rate_by_mode.png)

## Table of contents
1. [Business problem](#business-problem)
2. [Headline findings](#headline-findings)
3. [Charts](#charts)
4. [Model results](#model-results)
5. [Quick start](#quick-start)
6. [Using the dashboard](#using-the-dashboard)
7. [Project structure](#project-structure)
8. [Data and preparation](#data-and-preparation)
9. [Methodology](#methodology)
10. [Recommendations](#recommendations)
11. [Limitations](#limitations)
12. [Troubleshooting](#troubleshooting)

## Business problem
APL Logistics (KWE Group) wants to know which orders are likely to be late **before** they are shipped, so the operations team can act early.

## Headline findings
| Question | Finding |
| --- | --- |
| How often are items late? | **57.3%** of 172,765 shipped order items. |
| What drives lateness? | Shipping mode. First Class 100%, Second Class 79.8%, Same Day 47.9%, Standard Class 39.8%. |
| Do market or segment matter? | Barely. Markets range from 56.8% to 57.7%, segments from 57.1% to 57.6%. |
| Does machine learning help? | Little. A shipping-mode rule scores ROC-AUC 0.750; Random Forest scores 0.744. |
| Is the High risk group useful? | Yes. 87.6% of High risk test items were late. |

## Charts
### Delivery overview
![Overview](outputs/figures/01_overview.png)

### Promised vs actual shipping days
![Promised vs actual](outputs/figures/03_promised_vs_actual.png)

### Market, segment and region
![Market, segment and region](outputs/figures/04_market_segment_region.png)

### ROC and precision-recall curves
![ROC and PR curves](outputs/figures/05_roc_pr_curves.png)

### Confusion matrices
![Confusion matrices](outputs/figures/06_confusion_matrices.png)

### Calibration
![Calibration](outputs/figures/07_calibration.png)

### What the model relies on
![Feature groups](outputs/figures/08_feature_groups.png)

### Risk categories
![Risk categories](outputs/figures/09_risk_categories.png)

## Model results
Test set of 34,549 items, 0.5 threshold. Lower Brier is better.

| Model | ROC-AUC | PR-AUC | Precision | Recall | F1 | Brier |
| --- | --- | --- | --- | --- | --- | --- |
| Shipping mode rule | 0.750 | 0.791 | 0.893 | 0.548 | 0.679 | 0.185 |
| Logistic Regression | 0.740 | 0.803 | 0.838 | 0.572 | 0.680 | 0.191 |
| Random Forest | 0.744 | 0.809 | 0.832 | 0.590 | 0.690 | 0.189 |
| XGBoost | 0.741 | 0.805 | 0.840 | 0.573 | 0.682 | 0.191 |

## Quick start
The dataset is not included. Put `APL_Logistics.csv` next to `app.py`.

```bash
pip install -r requirements.txt
python train.py APL_Logistics.csv      # models, metrics and scored test orders
python analysis.py APL_Logistics.csv   # charts in outputs/figures
streamlit run app.py                   # dashboard
```

## Using the dashboard
**Sidebar:** shipping mode, market, region, customer segment and risk threshold filters.

| Tab | What it shows |
| --- | --- |
| Risk overview | Risk distribution, high risk count and model comparison |
| Order prediction | One item's late probability and its main factors |
| Region and mode | Risk heatmap by region and comparison by shipping mode |
| Action panel | High risk items in priority order, with CSV download |

## Project structure
```
├── app.py             Streamlit dashboard
├── train.py           Cleaning, features, training and evaluation
├── analysis.py        Draws the charts
├── requirements.txt
├── metrics.csv        Model scores
├── importance.csv     Feature importance
├── outputs/
│   ├── results.json   Numbers behind the charts
│   └── figures/       Nine charts
└── reports/           Research paper and executive summary
```

## Data and preparation
180,519 order items with 40 columns. 7,754 cancelled shipments, including suspected fraud, were removed because they never shipped.

## Methodology
- **Leakage control:** actual shipping days, delivery status and order status are excluded.
- **Features:** shipping pressure, express mode flag, order complexity and target-encoded locations.
- **Split:** about 60% train, 20% validation, 20% test, with each customer in only one part.
- **Models:** Logistic Regression, Random Forest and XGBoost with class weights and isotonic calibration.
- **Risk categories:** Low below 0.40, Medium 0.40 to below 0.70, High 0.70 and above.

## Recommendations
1. Check the First Class delivery records, then promise 2 days if they are correct.
2. Review the 2-day Second Class promise; delivery averages 4 days.
3. Use shipping mode as the early warning flag for now.
4. Record dispatch times, carrier, warehouse and workload to improve future models.

## Limitations
- No order dates, so changes over time are untested.
- No order ID, so results are per item.
- Payment type, prices, discounts and profit are assumed known before dispatch.
- Findings are associations, not proof of cause.

## Troubleshooting
| Problem | Fix |
| --- | --- |
| `ModuleNotFoundError` | `pip install -r requirements.txt` |
| `model.joblib` not found | Run `train.py` first |
| `test_predictions.csv` not found | Run `train.py` before `analysis.py` |
