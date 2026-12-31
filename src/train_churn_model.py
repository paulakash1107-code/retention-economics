# ============================================================
# ANTBOX DATA SCIENTIST ASSIGNMENT
# PART C: CHURN MODEL VS BASELINE
# ============================================================

import os
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, FunctionTransformer
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    brier_score_loss
)

from sklearn.calibration import calibration_curve


# ============================================================
# 1. CONFIGURATION
# ============================================================

DATA_PATH = "data/processed/historical_churn_dataset.parquet"

REPORT_DIR = "reports"
MODEL_DIR = "models"

os.makedirs(REPORT_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)

TARGET = "churn_90d"

TRAIN_CUTOFFS = [
    "2010-06-30",
    "2010-09-30"
]

TEST_CUTOFFS = [
    "2010-12-31",
    "2011-03-31",
    "2011-06-30"
]

FEATURES = [
    "Frequency",
    "Monetary",
    "Total_Quantity",
    "Unique_Products",
    "Recency",
    "Average_Order_Value",
    "Customer_Age_Days",
    "Orders_Last_30D",
    "Spend_Last_30D",
    "Orders_Last_90D",
    "Spend_Last_90D"
]


# ============================================================
# 2. LOAD DATA
# ============================================================

print("\n========== LOADING DATA ==========")

df = pd.read_parquet(DATA_PATH)

df["cutoff_date"] = pd.to_datetime(df["cutoff_date"])

print("Dataset shape:", df.shape)


# ============================================================
# 3. TEMPORAL TRAIN-TEST SPLIT
# ============================================================

print("\n========== TEMPORAL SPLIT ==========")

train = df[
    df["cutoff_date"].isin(pd.to_datetime(TRAIN_CUTOFFS))
].copy()

test = df[
    df["cutoff_date"].isin(pd.to_datetime(TEST_CUTOFFS))
].copy()

assert len(train) > 0
assert len(test) > 0

assert train["cutoff_date"].max() < test["cutoff_date"].min()

X_train = train[FEATURES]
y_train = train[TARGET]

X_test = test[FEATURES]
y_test = test[TARGET]

print("Training records:", len(train))
print("Testing records:", len(test))

print("\nTraining churn rate:", round(y_train.mean(), 4))
print("Testing churn rate:", round(y_test.mean(), 4))


# ============================================================
# 4. RECENCY-BASED BASELINE
# ============================================================

print("\n========== RECENCY BASELINE ==========")

# Define recency groups.
# Boundaries are fixed in advance.
bins = [-np.inf, 30, 60, 90, 180, np.inf]

labels = [
    "0-30 days",
    "31-60 days",
    "61-90 days",
    "91-180 days",
    "Above 180 days"
]

train["Recency_Group"] = pd.cut(
    train["Recency"],
    bins=bins,
    labels=labels
)

test["Recency_Group"] = pd.cut(
    test["Recency"],
    bins=bins,
    labels=labels
)

# Calculate training-only churn probabilities.
# Beta-style smoothing prevents extreme probabilities
# when a group contains relatively few customers.

global_churn_rate = y_train.mean()

baseline_table = train.groupby(
    "Recency_Group",
    observed=False
)[TARGET].agg(["count", "sum", "mean"])

SMOOTHING_STRENGTH = 20

baseline_table["Baseline_Probability"] = (
    baseline_table["sum"]
    + SMOOTHING_STRENGTH * global_churn_rate
) / (
    baseline_table["count"] + SMOOTHING_STRENGTH
)

print("\nTraining-derived recency probabilities:")
print(baseline_table.to_string())

# Apply training-derived probabilities to test data.
# No test labels are used to calculate these probabilities.

recency_mapping = baseline_table[
    "Baseline_Probability"
].to_dict()

test["Baseline_Probability"] = (
    test["Recency_Group"]
    .map(recency_mapping)
    .astype(float)
)

test["Baseline_Probability"] = (
    test["Baseline_Probability"].fillna(global_churn_rate)
)


# ============================================================
# 5. LOGISTIC REGRESSION PIPELINE
# ============================================================

print("\n========== TRAINING LOGISTIC REGRESSION ==========")

model = Pipeline([
    (
        "imputer",
        SimpleImputer(strategy="median")
    ),

    (
        "log_transform",
        FunctionTransformer(
            np.log1p,
            feature_names_out="one-to-one"
        )
    ),

    (
        "scaler",
        StandardScaler()
    ),

    (
        "classifier",
       LogisticRegression(
            alpha=1.0,
            l1_ratio=0.0,
            solver="lbfgs",
            max_iter=3000,
            random_state=42
        )
    )
])

# Fit using training data only.
model.fit(X_train, y_train)

print("Logistic Regression training completed.")

# Predict probabilities on the out-of-time test data.
test["Model_Probability"] = model.predict_proba(
    X_test
)[:, 1]


# ============================================================
# 6. EVALUATION FUNCTION
# ============================================================

def evaluate_model(y_true, probabilities, model_name):

    return {
        "Model": model_name,
        "PR_AUC": average_precision_score(
            y_true, probabilities
        ),
        "ROC_AUC": roc_auc_score(
            y_true, probabilities
        ),
        "Brier_Score": brier_score_loss(
            y_true, probabilities
        )
    }


# ============================================================
# 7. OVERALL OUT-OF-TIME EVALUATION
# ============================================================

print("\n========== OVERALL TEST PERFORMANCE ==========")

results = []

results.append(
    evaluate_model(
        y_test,
        test["Baseline_Probability"],
        "Recency Baseline"
    )
)

results.append(
    evaluate_model(
        y_test,
        test["Model_Probability"],
        "Logistic Regression"
    )
)

overall_results = pd.DataFrame(results)

print(overall_results.to_string(index=False))


# ============================================================
# 8. CUTOFF-WISE EVALUATION
# ============================================================

print("\n========== CUTOFF-WISE PERFORMANCE ==========")

cutoff_results = []

for cutoff in TEST_CUTOFFS:

    subset = test[
        test["cutoff_date"] == pd.Timestamp(cutoff)
    ]

    y_true = subset[TARGET]

    for model_name, probability_column in [
        ("Recency Baseline", "Baseline_Probability"),
        ("Logistic Regression", "Model_Probability")
    ]:

        metrics = evaluate_model(
            y_true,
            subset[probability_column],
            model_name
        )

        metrics["Cutoff_Date"] = cutoff
        metrics["Customers"] = len(subset)
        metrics["Actual_Churn_Rate"] = y_true.mean()

        cutoff_results.append(metrics)

cutoff_results = pd.DataFrame(cutoff_results)

print(cutoff_results.to_string(index=False))


# ============================================================
# 9. SAVE EVALUATION REPORTS
# ============================================================

overall_results.to_csv(
    os.path.join(REPORT_DIR, "model_overall_evaluation.csv"),
    index=False
)

cutoff_results.to_csv(
    os.path.join(REPORT_DIR, "model_cutoff_evaluation.csv"),
    index=False
)

baseline_table.to_csv(
    os.path.join(REPORT_DIR, "recency_baseline_mapping.csv")
)


# ============================================================
# 10. RELIABILITY / CALIBRATION CHART
# ============================================================

print("\n========== GENERATING RELIABILITY CHART ==========")

plt.figure(figsize=(9, 7))

plt.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    label="Perfect Calibration"
)

for model_name, probability_column in [
    ("Recency Baseline", "Baseline_Probability"),
    ("Logistic Regression", "Model_Probability")
]:

    fraction_positive, mean_predicted = calibration_curve(
        y_test,
        test[probability_column],
        n_bins=10,
        strategy="quantile"
    )

    plt.plot(
        mean_predicted,
        fraction_positive,
        marker="o",
        label=model_name
    )

plt.xlabel("Mean Predicted Churn Probability")
plt.ylabel("Observed Churn Rate")

plt.title("Churn Model Reliability Diagram")

plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    os.path.join(REPORT_DIR, "reliability_diagram.png"),
    dpi=300
)

plt.close()


# ============================================================
# 11. SAVE MODEL
# ============================================================

joblib.dump(
    model,
    os.path.join(MODEL_DIR, "logistic_regression_churn.joblib")
)

with open(
    os.path.join(MODEL_DIR, "model_config.json"),
    "w"
) as file:

    json.dump(
        {
            "features": FEATURES,
            "target": TARGET,
            "training_cutoffs": TRAIN_CUTOFFS,
            "testing_cutoffs": TEST_CUTOFFS,
            "model": "L2 Regularised Logistic Regression",
            "C": 1.0
        },
        file,
        indent=4
    )


# ============================================================
# 12. SAVE TEST PREDICTIONS FOR PART D
# ============================================================

prediction_columns = [
    "Customer ID",
    "cutoff_date",
    TARGET,
    "Recency",
    "Spend_Last_90D",
    "Baseline_Probability",
    "Model_Probability"
]

test[prediction_columns].to_parquet(
    "data/processed/churn_model_test_predictions.parquet",
    index=False
)

test[prediction_columns].to_csv(
    "data/processed/churn_model_test_predictions.csv",
    index=False
)


# ============================================================
# 13. FINAL SUMMARY
# ============================================================

print("\n========== PART C MODEL TRAINING COMPLETED ==========")

print("\nGenerated files:")

print("1. reports/model_overall_evaluation.csv")
print("2. reports/model_cutoff_evaluation.csv")
print("3. reports/recency_baseline_mapping.csv")
print("4. reports/reliability_diagram.png")
print("5. models/logistic_regression_churn.joblib")
print("6. models/model_config.json")
print("7. data/processed/churn_model_test_predictions.parquet")
print("8. data/processed/churn_model_test_predictions.csv")

print("\nPart C modelling pipeline executed successfully.")