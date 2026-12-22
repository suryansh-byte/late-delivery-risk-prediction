# late-delivery-risk-prediction
Predicts late delivery risk before dispatch using 180K APL Logistics order records. Compares Logistic Regression, Random Forest and XGBoost against a shipping-mode baseline, with leakage control and probability calibration. Includes a Streamlit dashboard for risk scores, region and mode analysis, and a priority action list.

## Run
1. `pip install -r requirements.txt`
2. Put `APL_Logistics.csv` in this folder (not included in the repo)
3. `python train.py APL_Logistics.csv`
4. `streamlit run app.py`

## Result
Random Forest reached a test ROC-AUC of 0.744. A rule using shipping mode alone reached 0.750,
so shipping mode carries almost all of the predictive signal. See `reports/`.
