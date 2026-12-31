# Part C: Churn Prediction Methodology

## 1. Objective

The objective of Part C was to predict whether an active customer would churn within the next 90 days.

Two approaches were implemented and compared:

1. A simple recency-based baseline.
2. An L2-regularised Logistic Regression model.

Both approaches were evaluated using out-of-time testing to assess their ability to generalise to future customer behaviour.

## 2. Dataset

The historical churn dataset generated in Part B was used.

- Total snapshot records: 19,429
- Unique customers across snapshots: 5,043
- Observation window: 365 days
- Prediction horizon: 90 days
- Target variable: `churn_90d`

Target definition:

- `1`: Customer made no valid purchase during the following 90 days.
- `0`: Customer made at least one valid purchase during the following 90 days.

Only customers satisfying the active-customer eligibility rule from Part B were included.

## 3. Temporal Train-Test Split

A chronological split was used to prevent future information from entering model training.

**Training data:**
- Cutoff: 30 June 2010
- Cutoff: 30 September 2010
- Total records: 6,538
- Churn rate: 48.93%

**Testing data:**
- Cutoff: 31 December 2010
- Cutoff: 31 March 2011
- Cutoff: 30 June 2011
- Total records: 12,891
- Churn rate: 63.57%

The training cutoffs precede the testing cutoffs, and the training prediction horizons had matured before the first testing cutoff.

No random customer-level train-test split was used.

## 4. Feature Engineering

Eleven numerical features were selected:

1. Frequency
2. Monetary
3. Total_Quantity
4. Unique_Products
5. Recency
6. Average_Order_Value
7. Customer_Age_Days
8. Orders_Last_30D
9. Spend_Last_30D
10. Orders_Last_90D
11. Spend_Last_90D

Customer identifiers and raw transaction dates were excluded because they were not intended as predictive numerical inputs.

Redundant features (`Orders_Last_365D` and `Spend_Last_365D`) were excluded because they duplicated Frequency and Monetary respectively.

The selected features describe purchase frequency, spending behaviour, customer activity and purchasing recency.

## 5. Baseline Model: Recency-Based Rule

A recency-based baseline was developed to establish a simple benchmark.

Customers were grouped according to their days since their last purchase:

- 0–30 days
- 31–60 days
- 61–90 days
- 91–180 days
- Above 180 days

For each group, the historical churn rate was calculated using training data only.

A smoothed probability estimate was then calculated using the overall training churn rate, with a smoothing strength of 20.

This approach provides a simple churn probability based on customer purchase inactivity without requiring a machine learning model.

The resulting probabilities were applied to the out-of-time test customers.

## 6. Machine Learning Model: Logistic Regression

An L2-regularised Logistic Regression classifier was implemented.

The preprocessing and modelling pipeline consisted of:

1. Median imputation.
2. Log1p transformation of non-negative numerical features.
3. StandardScaler normalisation.
4. Logistic Regression classification.

The model used:

- Regularisation: L2
- Alpha: 1.0
- Solver: lbfgs
- Maximum iterations: 3,000
- Random state: 42

The model was fitted exclusively on the training dataset.

It generated churn probabilities for customers in the three future testing periods.

## 7. Evaluation Metrics

Both models were evaluated using three metrics.

**Precision-Recall AUC (PR-AUC):**

Measures the trade-off between precision and recall across classification thresholds. It is useful for evaluating churn prediction, particularly when class proportions vary.

**ROC-AUC:**

Measures the model's ability to rank churned customers above non-churned customers.

**Brier Score:**

Measures the mean squared difference between predicted probabilities and actual binary outcomes. Lower values indicate better probabilistic predictions.

Overall results:

| Metric | Recency Baseline | Logistic Regression |
|---|---:|---:|
| PR-AUC | 0.773605 | 0.834917 |
| ROC-AUC | 0.711373 | 0.781147 |
| Brier Score | 0.213122 | 0.203135 |

The Logistic Regression model outperformed the recency baseline across all three metrics.

## 8. Cutoff-Wise Evaluation

Performance was also evaluated separately for every testing cutoff.

| Testing Cutoff | Model | PR-AUC | ROC-AUC | Brier Score |
|---|---|---:|---:|---:|
| 31 Dec 2010 | Baseline | 0.790645 | 0.696129 | 0.224282 |
| 31 Dec 2010 | Logistic Regression | 0.861390 | 0.787296 | 0.215587 |
| 31 Mar 2011 | Baseline | 0.757932 | 0.707776 | 0.211816 |
| 31 Mar 2011 | Logistic Regression | 0.819605 | 0.774653 | 0.199901 |
| 30 Jun 2011 | Baseline | 0.779186 | 0.738236 | 0.203507 |
| 30 Jun 2011 | Logistic Regression | 0.829352 | 0.790566 | 0.194189 |

The Logistic Regression model outperformed the baseline in all three testing periods.

## 9. Probability Calibration

A reliability diagram was generated using the out-of-time test predictions.

The chart compares mean predicted churn probabilities against observed churn rates.

The Logistic Regression curve generally lies above the perfect-calibration reference line, indicating that the model tends to underestimate actual churn probabilities.

Although the model demonstrates good ranking performance, its predicted probabilities are not perfectly calibrated.

This limitation should be considered before using the probabilities as absolute estimates of churn risk in business decisions.

No calibration was performed using the test data.

## 10. Model Interpretability

The trained Logistic Regression coefficients were extracted and converted into odds ratios.

Frequency had the largest absolute coefficient, with a negative association with churn.

This suggests that higher purchase frequency is associated with lower churn odds, conditional on the other model features.

Other features, including Monetary, Average_Order_Value and recent purchasing activity, also contributed to the model's predictions.

Because several purchasing features are correlated, coefficients should be interpreted as conditional associations rather than independent causal effects.

## 11. Limitations

1. The training and testing churn rates differ considerably: 48.93% and 63.57%, respectively. This indicates a temporal change in the observed customer population or behaviour.
2. The reliability diagram indicates systematic underestimation of churn probabilities.
3. Correlation between purchasing features can affect individual coefficient interpretations.
4. The analysis uses historical retail transactions and does not establish that the observed relationships will remain unchanged in future business environments.

## 12. Conclusion

The L2-regularised Logistic Regression model outperformed the recency-based baseline across PR-AUC, ROC-AUC and Brier Score.

Its performance advantage was maintained across all three out-of-time testing cutoffs.

The results demonstrate that combining multiple purchasing behaviour features provides more useful churn predictions than relying exclusively on customer recency.

The saved model predictions will be used in Part D to compare customer retention targeting strategies under a fixed budget.