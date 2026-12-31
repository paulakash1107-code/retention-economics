# Retention Economics

### Live Application

[Open Retention Economics](https://retentionintelligence.streamlit.app/)
### Customer Behaviour, Churn Modelling & Campaign Optimisation

An end-to-end data science project investigating customer purchasing behaviour, predicting 90-day churn and evaluating economically informed retention strategies under constrained campaign budgets.

Developed as part of the AntBox Data Scientist Internship Assignment.

---

## 1. Project Overview

Customer retention campaigns operate under limited budgets. Identifying customers who are likely to churn is only part of the problem. Businesses must also determine whether the potential value of retaining a customer justifies the intervention cost.

This project develops a reproducible analytical pipeline to:

- Audit and clean historical retail transaction data.
- Construct leakage-aware temporal churn datasets.
- Predict customer churn over a 90-day horizon.
- Compare a recency-based baseline against regularised Logistic Regression.
- Evaluate three customer targeting policies under a fixed campaign budget.
- Estimate the expected economic value of retention interventions.
- Provide an interactive dashboard for exploring campaign assumptions and customer-level recommendations.

The central objective is to move beyond churn prediction and evaluate which customers represent economically worthwhile retention opportunities.

## 2. Dataset

**Source:** [UCI Machine Learning Repository — Online Retail II](https://archive.ics.uci.edu/dataset/502/online+retail+ii)

The dataset contains historical transactions from a UK-based online retail business spanning December 2009 to December 2011.

Key data-quality challenges addressed include:

- Missing customer identifiers.
- Cancelled invoices.
- Negative quantities and prices.
- Duplicate transactions.
- Wholesale purchasing behaviour.
- Customers purchasing across multiple countries.
- Seasonal variation in purchasing activity.

The raw dataset is not included in this repository.

Obtain it from the UCI Machine Learning Repository and place the Excel file at:

`data/raw/online_retail_II.xlsx`

## 3. Project Structure

```text
RETENTION-ECONOMICS/
|
|-- app/
|   |-- streamlit_app.py
|
|-- data/
|   |-- raw/
|   |-- processed/
|
|-- models/
|   |-- logistic_regression_churn.joblib
|   |-- model_config.json
|
|-- reports/
|   |-- part_A_methodology.md
|   |-- part_B_methodology.md
|   |-- part_C_methodology.md
|   |-- part_D_methodology.md
|   |-- evaluation and audit reports
|
|-- src/
|   |-- data_loader.py
|   |-- data_audit.py
|   |-- data_cleaning.py
|   |-- build_churn_dataset.py
|   |-- leakage_utils.py
|   |-- train_churn_model.py
|   |-- analyze_model_coefficients.py
|   |-- targeting_simulation.py
|   |-- validation and analysis scripts
|
|-- tests/
|   |-- test_leakage.py
|   |-- test_targeting.py
|
|-- requirements.txt
|-- README.md
```

## 4. Methodology

### Part A — Data Cleaning and Quality Audit

The raw transaction dataset was audited and cleaned using reproducible Python scripts.

The cleaning process included:

- Duplicate transaction removal.
- Cancellation identification.
- Missing customer ID handling.
- Invalid quantity and price handling.
- Date validation.
- Customer-level aggregation.

**Final cleaning results:**

| Metric | Result |
|---|---:|
| Original transaction rows | 1,067,371 |
| Duplicate rows removed | 34,335 |
| Clean transaction rows | 779,495 |
| Unique customers | 5,881 |
| Clean recorded revenue | £17,374,804.27 |

Recorded revenue was reconciled across the original, deduplicated and cleaned datasets, with a reconciliation difference of zero.

Genuine high-value customers were retained rather than automatically removed as outliers.

### Part B — Temporal Backtesting

A time-based churn dataset was constructed using five historical cutoff dates:

- 30 June 2010
- 30 September 2010
- 31 December 2010
- 31 March 2011
- 30 June 2011

For each cutoff:

- Observation window: Previous 365 days.
- Prediction window: Following 90 days.
- Active customer: At least one valid purchase during the observation window.
- Churn label: No valid purchase during the following 90 days.

Historical features were constructed using information available at each cutoff.

Cancellation matching was audited to identify potentially invalidated historical purchases. Uniquely matched late cancellations were excluded where applicable. Ambiguous and unmatched cancellation records remain a documented limitation.

Independent temporal validation and automated leakage tests were implemented.

### Part C — Churn Prediction

Two approaches were evaluated:

1. Recency-based probability baseline.
2. Regularised Logistic Regression.

A temporal split was used:

- **Training:** June and September 2010 snapshots.
- **Testing:** December 2010, March 2011 and June 2011 snapshots.

Customer identifiers and future information were excluded from model features.

**Overall out-of-time test performance:**

| Metric | Recency Baseline | Logistic Regression |
|---|---:|---:|
| PR-AUC | 0.7736 | 0.8349 |
| ROC-AUC | 0.7114 | 0.7811 |
| Brier Score | 0.2131 | 0.2031 |

Logistic Regression outperformed the recency baseline across all three evaluation metrics.

Reliability analysis identified some probability underestimation, which is documented as a calibration limitation.

### Part D — Economic Targeting Simulation

Three targeting policies were compared under a fixed campaign budget.

**Policy A — Recency**

Prioritises customers based on days since their last purchase.

**Policy B — Churn Probability**

Prioritises customers with the highest predicted churn probability.

**Policy C — Expected Net Value**

Prioritises customers based on their estimated economic value from a retention intervention.

Expected net value:

`P(churn) × Save Rate × Gross Margin × Expected Spend − Retention Cost`

Assignment default assumptions:

| Parameter | Value |
|---|---:|
| Retention cost | $15 |
| Gross margin | 30% |
| Save rate | 25% |
| Targeting budget | 10% |
| Expected spend | Last 90-day spend |

Retention costs were converted into GBP using historical exchange-rate assumptions for the corresponding evaluation periods.

**Aggregate results across the three test windows:**

| Policy | Expected Net Profit | Expected ROI |
|---|---:|---:|
| A — Recency | -£12,140.67 | -100.00% |
| B — Churn Probability | -£11,392.44 | -93.84% |
| C — Expected Net Value | £27,998.14 | 230.61% |

Under the specified assumptions, expected-value targeting substantially outperformed the other two policies.

These are model-based economic estimates, not experimentally measured campaign profits. The assumed save rate is not a measured causal treatment effect.

### Stretch Analysis

Three additional analyses were conducted to examine model reliability and the stability of the targeting strategy.

**1. Temporal Calibration**

A Platt scaling calibrator was fitted using the September 2010 validation window and evaluated on the three later test windows.

Calibration did not improve out-of-time performance. The overall Brier score increased from 0.1972 before calibration to 0.2061 after calibration. The Expected Calibration Error (ECE), calculated using 10 quantile-based bins, also increased from 0.1458 to 0.1703 after calibration. The original uncalibrated model was therefore retained.

**2. Feature and Temporal Drift**

Population Stability Index (PSI) and Kolmogorov-Smirnov (KS) statistics were used to examine changes in customer behaviour between training and evaluation periods.

Recency showed substantial distribution shifts, with PSI values of 1.254 in December 2010, 0.288 in March 2011 and 0.441 in June 2011. Customer age also showed considerable drift.

The Q4 comparison identified a particularly large shift in recency. These findings highlight the importance of monitoring temporal changes when applying historical customer models.

**3. Profit Uncertainty and Sensitivity**

A customer-level bootstrap with 2,000 iterations was used to estimate uncertainty in campaign profit.

Policy C achieved mean expected profit of £27,945, with a 95% bootstrap confidence interval of £23,903 to £33,344. It produced positive expected profit in all 2,000 iterations.

A sensitivity analysis varied save rate from 5% to 50% and gross margin from 10% to 60%. Policy C remained profitable throughout the tested grid. The break-even boundary was not reached within this range.

These estimates are conditional on the existing model predictions and campaign assumptions. They do not establish the causal effectiveness of a real retention campaign.

## 5. Interactive Dashboard

The Streamlit application provides an interface for exploring customer retention strategies and campaign economics.

Features include:

- Interactive campaign assumption controls.
- Customer eligibility and churn overview.
- Policy-level expected profit and ROI comparisons.
- Evaluation-window performance analysis.
- Customer-level churn probability and expected net value.
- Targeting recommendations based on expected value.

Run locally:

```bash
streamlit run app/streamlit_app.py
```

## 6. Installation and Reproducibility

Clone the repository:

```bash
git clone <YOUR_GITHUB_REPOSITORY_URL>
cd retention-economics
```

Create and activate an environment:

```bash
conda create -n retention-economics python=3.12
conda activate retention-economics
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run automated tests:

```bash
python -m pytest tests/ -v
```

The processed prediction dataset and trained model artefacts required by the dashboard are included in the repository.

The raw dataset must be obtained separately from UCI before rerunning the complete data-processing pipeline.

## 7. Limitations

- Historical transaction data does not establish the causal effectiveness of retention campaigns.
- Save rate and gross margin are scenario assumptions.
- Late cancellation matching is incomplete because some cancellation records cannot be uniquely linked to original purchases.
- Churn probability calibration is imperfect.
- Historical retail behaviour may not represent current customer behaviour.
- Economic estimates depend on the specified campaign assumptions and exchange rates.

## 8. Technologies

- Python 3.12
- Pandas and NumPy
- Scikit-learn
- SciPy
- Matplotlib and Seaborn
- Plotly
- Streamlit
- PyArrow
- Pytest

## 9. Author

Developed as an independent data science assignment project for the AntBox Data Scientist Internship selection process.

**Focus Areas:** Data Engineering | Temporal Validation | Predictive Modelling | Customer Analytics | Economic Optimisation

