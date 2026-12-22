
# Late Delivery Risk Prediction in Global Supply Chain Operations

> **An ML-based early warning system for late deliveries.**  
> Analyzes 180K APL Logistics order records to identify potential delivery delays before dispatch. Evaluates Logistic Regression, Random Forest, and XGBoost against a shipping-mode baseline, incorporating data leakage prevention and probability calibration. Includes an interactive Streamlit dashboard for risk assessment, operational analysis, and priority-based intervention.

![Late delivery rate by shipping mode](outputs/figures/02_late_rate_by_mode.png)

---

## Table of Contents

1. [Business Problem](#1-business-problem)
2. [Key Findings](#2-key-findings)
3. [Exploratory Data Analysis](#3-exploratory-data-analysis)
4. [Model Performance](#4-model-performance)
5. [Getting Started](#5-getting-started)
6. [Interactive Dashboard](#6-interactive-dashboard)
7. [Project Structure](#7-project-structure)
8. [Dataset and Preparation](#8-dataset-and-preparation)
9. [Methodology](#9-methodology)
10. [Business Recommendations](#10-business-recommendations)
11. [Limitations](#11-limitations)
12. [Troubleshooting](#12-troubleshooting)

---

## 1. Business Problem

Late deliveries create operational inefficiencies, affect customer satisfaction, and make supply chain planning more difficult.

This project addresses a central operational question:

**Can we identify orders at risk of late delivery before dispatch, allowing logistics teams to take preventive action?**

Using historical APL Logistics order data, the project investigates delivery patterns, evaluates predictive models, and develops an early warning framework to support proactive logistics decisions.

---

## 2. Key Findings

| Business Question | Key Finding |
|---|---|
| How frequently do deliveries arrive late? | **57.3%** of 172,765 shipped order items were late. |
| Which factor is most associated with lateness? | Shipping mode. First Class: 100%, Second Class: 79.8%, Same Day: 47.9%, Standard Class: 39.8%. |
| Do market and customer segment significantly differ? | Differences are small. Markets range from 56.8% to 57.7%, and segments from 57.1% to 57.6%. |
| Does machine learning outperform a simple baseline? | Not consistently. Shipping-mode baseline achieves ROC-AUC 0.750, compared with 0.744 for Random Forest. |
| Can risk categorization support intervention? | Yes. **87.6%** of items classified as High Risk in the test set were late. |

**Main takeaway:** Shipping mode provides a strong early indicator of delivery risk, while the evaluated machine-learning models offer limited improvement over the baseline.

---

## 3. Exploratory Data Analysis

The following visualizations summarize delivery performance, operational patterns, model evaluation, and risk segmentation.

### 3.1 Delivery Overview

![Delivery overview](outputs/figures/01_overview.png)

### 3.2 Promised vs. Actual Shipping Days

![Promised vs actual shipping days](outputs/figures/03_promised_vs_actual.png)

### 3.3 Market, Customer Segment and Region Analysis

![Market, segment and region](outputs/figures/04_market_segment_region.png)

### 3.4 ROC and Precision-Recall Curves

![ROC and PR curves](outputs/figures/05_roc_pr_curves.png)

### 3.5 Confusion Matrices

![Confusion matrices](outputs/figures/06_confusion_matrices.png)

### 3.6 Probability Calibration

![Calibration](outputs/figures/07_calibration.png)

### 3.7 Model Feature Groups

![Feature groups](outputs/figures/08_feature_groups.png)

### 3.8 Delivery Risk Categories

![Risk categories](outputs/figures/09_risk_categories.png)

---

## 4. Model Performance

Models were evaluated on a held-out test set containing **34,549 order items**, using a classification threshold of 0.5.

| Model | ROC-AUC | PR-AUC | Precision | Recall | F1-Score | Brier Score |
|---|---:|---:|---:|---:|---:|---:|
| Shipping Mode Rule | **0.750** | 0.791 | 0.893 | 0.548 | 0.679 | **0.185** |
| Logistic Regression | 0.740 | 0.803 | 0.838 | 0.572 | 0.680 | 0.191 |
| Random Forest | 0.744 | **0.809** | 0.832 | **0.590** | **0.690** | 0.189 |
| XGBoost | 0.741 | 0.805 | 0.840 | 0.573 | 0.682 | 0.191 |

*Lower Brier Score indicates better probability accuracy.*

### Model Interpretation

- **Shipping Mode Rule:** Achieves the highest ROC-AUC and lowest Brier Score.
- **Logistic Regression:** Provides a relatively simple and interpretable predictive approach.
- **Random Forest:** Achieves the highest PR-AUC, recall, and F1-score among the evaluated models.
- **XGBoost:** Delivers competitive results but does not establish a clear advantage over the other approaches.

The results suggest that model complexity alone does not guarantee better predictive performance. Shipping mode already captures a substantial portion of the available delivery-risk signal.

---

## 5. Getting Started

### Prerequisites

- Python 3.9 or later
- pip package manager
- A local copy of the project repository
- APL Logistics dataset (`APL_Logistics.csv`)

> **Note:** The dataset is not included in this repository. Place `APL_Logistics.csv` in the project root, alongside `app.py`.

### Installation

Clone the repository:

```bash
git clone https://github.com/suryansh-byte/late-delivery-risk-prediction.git
cd late-delivery-risk-prediction
```

Install dependencies:

```bash
pip install -r requirements-train.txt
```

### Run the Project

**1. Train and evaluate the models**

```bash
python train.py APL_Logistics.csv
```

**2. Generate analysis and visualizations**

```bash
python analysis.py APL_Logistics.csv
```

**3. Launch the Streamlit dashboard**

```bash
streamlit run app.py
```

---

## 6. Interactive Dashboard

The project includes a Streamlit dashboard designed to make delivery-risk analysis accessible and actionable.

### Available Filters

- Shipping Mode
- Market
- Region
- Customer Segment
- Risk Threshold

### Dashboard Sections

| Dashboard Tab | Functionality |
|---|---|
| Risk Overview | Risk distribution, high-risk order count, and model comparison. |
| Order Prediction | Individual order's late-delivery probability and its main contributing factors. |
| Region and Mode | Regional risk patterns and shipping-mode comparisons. |
| Action Panel | High-risk items in priority order, with CSV export. |

---

## 7. Project Structure

```text
late-delivery-risk-prediction/
│
├── app.py
├── train.py
├── analysis.py
├── requirements.txt
│
├── metrics.csv
├── importance.csv
│
├── outputs/
│   ├── results.json
│   └── figures/
│
└── docs/
    ├── research_paper.pdf
    └── executive_summary.pdf
```

---

## 8. Dataset and Preparation

The analysis uses an APL Logistics dataset containing:

- **180,519** order items.
- **40** original columns.
- **172,765** shipped order items retained for delivery analysis.

A total of 7,754 cancelled shipments, including suspected fraud cases, were removed because these orders were not shipped.

Data preparation focused on making the dataset suitable for pre-dispatch prediction while preventing information from the actual delivery outcome from entering the model.

---

## 9. Methodology

### 9.1 Data Leakage Prevention

Features that reveal the actual shipping or delivery outcome were excluded from model training:

- Actual shipping days.
- Delivery status.
- Order status.

### 9.2 Feature Engineering

The project uses operational and order-related features, including:

- Shipping pressure.
- Express shipping mode indicator.
- Order complexity.
- Target-encoded location information.

### 9.3 Dataset Splitting

The dataset was divided into approximately:

- 60% Training
- 20% Validation
- 20% Testing

Customer-level separation was maintained so that each customer appeared in only one partition.

### 9.4 Model Training

The following models were evaluated:

1. Logistic Regression
2. Random Forest
3. XGBoost

Class weights were incorporated to address class imbalance, and isotonic calibration was used to improve probability estimates.

### 9.5 Risk Classification

| Risk Category | Probability Range |
|---|---|
| Low Risk | Below 0.40 |
| Medium Risk | 0.40 to below 0.70 |
| High Risk | 0.70 and above |

This categorization provides a practical way to prioritize orders requiring operational attention.

---

## 10. Business Recommendations

1. **Investigate First Class deliveries:** Examine the observed 100% late-delivery rate and validate whether the two-day delivery promise is appropriate.
2. **Review Second Class commitments:** The observed average delivery duration is four days against a two-day promise.
3. **Use shipping mode as an early warning indicator:** It currently provides a strong and relatively simple signal for identifying potential delivery delays.
4. **Improve operational data collection:** Capture dispatch timestamps, carrier information, warehouse details, and workload data to support more informative future models.

---

## 11. Limitations

- **Temporal analysis:** Order dates are unavailable, preventing analysis of changes in delivery performance over time.
- **Order-level granularity:** Order IDs are unavailable, so the analysis is conducted at the individual item level.
- **Feature availability:** Payment type, prices, discounts, and profit are assumed to be available before dispatch.
- **Causal interpretation:** Identified relationships represent associations and do not establish direct causation.
- **Predictive performance:** The evaluated machine-learning models do not consistently outperform the shipping-mode baseline.

---

## 12. Troubleshooting

| Issue | Suggested Solution |
|---|---|
| `ModuleNotFoundError` | Run `pip install -r requirements-train.txt`. |
| `model.joblib` not found | Run `train.py` before launching the dashboard. |
| `test_predictions.csv` not found | Run `train.py` before executing `analysis.py`. |
| Dataset not found | Ensure `APL_Logistics.csv` is placed in the project root directory. |

---

## Research Documentation

The detailed research paper and executive summary are available below:

- [Research Paper](docs/research_paper.pdf)
- [Executive Summary](docs/executive_summary.pdf)

---

**Project Focus:** Machine Learning · Predictive Analytics · Supply Chain Operations · Risk Assessment · Streamlit

