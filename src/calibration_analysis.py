# ============================================================
# RETENTION ECONOMICS
# STRETCH: TEMPORAL PROBABILITY CALIBRATION
# ============================================================

import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, FunctionTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss
from sklearn.calibration import calibration_curve

from scipy.special import logit


# ============================================================
# 1. CONFIGURATION
# ============================================================

DATA_PATH = "data/processed/historical_churn_dataset.parquet"

REPORT_DIR = "reports"

os.makedirs(REPORT_DIR, exist_ok=True)

TARGET = "churn_90d"

FIT_CUTOFF = "2010-06-30"
CALIBRATION_CUTOFF = "2010-09-30"

TEST_CUTOFFS = [
    "2010-12-31",
    "2011-03-31",
    "2011-06-30"
]

N_ECE_BINS = 10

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
# 2. ECE CALCULATION
# ============================================================

def calculate_ece(actual, probabilities, n_bins=10):

    """
    Calculate Expected Calibration Error using quantile bins.

    ECE is the weighted average absolute difference between
    observed event frequency and mean predicted probability.

    Lower values indicate better calibration.
    """

    actual = np.asarray(actual)
    probabilities = np.asarray(probabilities)

    if len(actual) == 0:
        raise ValueError("Cannot calculate ECE on empty data.")

    if len(actual) != len(probabilities):
        raise ValueError(
            "Actual values and probabilities must have equal length."
        )

    if not np.isfinite(probabilities).all():
        raise ValueError("Probabilities contain non-finite values.")

    if np.any((probabilities < 0) | (probabilities > 1)):
        raise ValueError("Probabilities must be between 0 and 1.")

    data = pd.DataFrame({
        "Actual": actual,
        "Probability": probabilities
    })

    data["Bin"] = pd.qcut(
        data["Probability"],
        q=n_bins,
        labels=False,
        duplicates="drop"
    )

    bin_summary = data.groupby(
        "Bin",
        observed=True
    ).agg(
        Count=("Actual", "size"),
        Observed_Rate=("Actual", "mean"),
        Mean_Probability=("Probability", "mean")
    )

    bin_errors = (
        bin_summary["Count"] / len(data)
    ) * (
        bin_summary["Observed_Rate"]
        - bin_summary["Mean_Probability"]
    ).abs()

    return float(bin_errors.sum())


# ============================================================
# 3. LOAD AND SPLIT DATA
# ============================================================

print("\n========== LOADING DATA ==========")

df = pd.read_parquet(DATA_PATH)

df["cutoff_date"] = pd.to_datetime(df["cutoff_date"])

fit_data = df[
    df["cutoff_date"] == pd.Timestamp(FIT_CUTOFF)
].copy()

calibration_data = df[
    df["cutoff_date"] == pd.Timestamp(CALIBRATION_CUTOFF)
].copy()

test_data = df[
    df["cutoff_date"].isin(pd.to_datetime(TEST_CUTOFFS))
].copy()

assert len(fit_data) > 0
assert len(calibration_data) > 0
assert len(test_data) > 0

assert (
    fit_data["cutoff_date"].max()
    < calibration_data["cutoff_date"].min()
)

assert (
    calibration_data["cutoff_date"].max()
    < test_data["cutoff_date"].min()
)

print("Model fitting records:", len(fit_data))
print("Calibration records:", len(calibration_data))
print("Final test records:", len(test_data))

print("\nChurn rates:")

print(
    "Model fitting:",
    round(fit_data[TARGET].mean(), 4)
)

print(
    "Calibration:",
    round(calibration_data[TARGET].mean(), 4)
)

print(
    "Final test:",
    round(test_data[TARGET].mean(), 4)
)


# ============================================================
# 4. TRAIN BASE MODEL
# ============================================================

print("\n========== TRAINING BASE MODEL ==========")

X_fit = fit_data[FEATURES]
y_fit = fit_data[TARGET]

X_cal = calibration_data[FEATURES]
y_cal = calibration_data[TARGET]

X_test = test_data[FEATURES]
y_test = test_data[TARGET]

base_model = Pipeline([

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

base_model.fit(X_fit, y_fit)

print("Base model trained successfully.")


# ============================================================
# 5. GENERATE RAW PROBABILITIES
# ============================================================

print("\n========== GENERATING PROBABILITIES ==========")

cal_raw = base_model.predict_proba(X_cal)[:, 1]

test_raw = base_model.predict_proba(X_test)[:, 1]

EPSILON = 1e-6

cal_logits = logit(
    np.clip(cal_raw, EPSILON, 1 - EPSILON)
).reshape(-1, 1)

test_logits = logit(
    np.clip(test_raw, EPSILON, 1 - EPSILON)
).reshape(-1, 1)


# ============================================================
# 6. FIT PLATT SCALING
# ============================================================

print("\n========== FITTING PLATT SCALING ==========")

calibrator = LogisticRegression(
    alpha=1e-6,
    l1_ratio=0.0,
    solver="lbfgs",
    max_iter=1000,
    random_state=42
)

calibrator.fit(cal_logits, y_cal)

calibrated_probabilities = calibrator.predict_proba(
    test_logits
)[:, 1]

print("Calibration mapping fitted successfully.")

print(
    "Calibration intercept:",
    round(float(calibrator.intercept_[0]), 6)
)

print(
    "Calibration slope:",
    round(float(calibrator.coef_[0][0]), 6)
)


# ============================================================
# 7. PREPARE TEST RESULTS
# ============================================================

test_data["Raw_Probability"] = test_raw

test_data["Calibrated_Probability"] = calibrated_probabilities


# ============================================================
# 8. CUTOFF-WISE CALIBRATION EVALUATION
# ============================================================

print("\n========== CALIBRATION EVALUATION ==========")

results = []

for cutoff in TEST_CUTOFFS:

    subset = test_data[
        test_data["cutoff_date"] == pd.Timestamp(cutoff)
    ]

    actual = subset[TARGET]

    raw_prob = subset["Raw_Probability"]

    calibrated_prob = subset["Calibrated_Probability"]

    raw_brier = brier_score_loss(
        actual,
        raw_prob
    )

    calibrated_brier = brier_score_loss(
        actual,
        calibrated_prob
    )

    raw_ece = calculate_ece(
        actual,
        raw_prob,
        N_ECE_BINS
    )

    calibrated_ece = calculate_ece(
        actual,
        calibrated_prob,
        N_ECE_BINS
    )

    results.append({

        "Cutoff_Date": cutoff,

        "Customers": len(subset),

        "Actual_Churn_Rate": actual.mean(),

        "Mean_Raw_Probability": raw_prob.mean(),

        "Mean_Calibrated_Probability": calibrated_prob.mean(),

        "Raw_Brier_Score": raw_brier,

        "Calibrated_Brier_Score": calibrated_brier,

        "Brier_Improvement": raw_brier - calibrated_brier,

        "Raw_ECE": raw_ece,

        "Calibrated_ECE": calibrated_ece,

        "ECE_Improvement": raw_ece - calibrated_ece

    })


results_df = pd.DataFrame(results)

print(results_df.to_string(index=False))


# ============================================================
# 9. OVERALL EVALUATION
# ============================================================

overall_raw = brier_score_loss(
    test_data[TARGET],
    test_data["Raw_Probability"]
)

overall_calibrated = brier_score_loss(
    test_data[TARGET],
    test_data["Calibrated_Probability"]
)

overall_raw_ece = calculate_ece(
    test_data[TARGET],
    test_data["Raw_Probability"],
    N_ECE_BINS
)

overall_calibrated_ece = calculate_ece(
    test_data[TARGET],
    test_data["Calibrated_Probability"],
    N_ECE_BINS
)

overall_summary = pd.DataFrame([{

    "Test_Customers": len(test_data),

    "Actual_Churn_Rate": test_data[TARGET].mean(),

    "Mean_Raw_Probability": test_data["Raw_Probability"].mean(),

    "Mean_Calibrated_Probability": (
        test_data["Calibrated_Probability"].mean()
    ),

    "Raw_Brier_Score": overall_raw,

    "Calibrated_Brier_Score": overall_calibrated,

    "Brier_Improvement": overall_raw - overall_calibrated,

    "Raw_ECE": overall_raw_ece,

    "Calibrated_ECE": overall_calibrated_ece,

    "ECE_Improvement": (
        overall_raw_ece - overall_calibrated_ece
    )

}])


print("\n========== OVERALL RESULTS ==========")

print(overall_summary.to_string(index=False))


# ============================================================
# 10. SAVE EVALUATION REPORTS
# ============================================================

results_df.to_csv(
    os.path.join(
        REPORT_DIR,
        "temporal_calibration_evaluation.csv"
    ),
    index=False
)

overall_summary.to_csv(
    os.path.join(
        REPORT_DIR,
        "temporal_calibration_overall.csv"
    ),
    index=False
)


# ============================================================
# 11. RELIABILITY DIAGRAM
# ============================================================

print("\n========== GENERATING CALIBRATION CHART ==========")

plt.figure(figsize=(9, 7))

plt.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    label="Perfect Calibration"
)

for name, probabilities in [

    (
        "Raw Logistic Regression",
        test_data["Raw_Probability"]
    ),

    (
        "Platt Calibrated",
        test_data["Calibrated_Probability"]
    )

]:

    observed, predicted = calibration_curve(
        test_data[TARGET],
        probabilities,
        n_bins=N_ECE_BINS,
        strategy="quantile"
    )

    plt.plot(
        predicted,
        observed,
        marker="o",
        label=name
    )


plt.xlabel("Mean Predicted Churn Probability")

plt.ylabel("Observed Churn Rate")

plt.title("Temporal Calibration: Out-of-Time Test Data")

plt.legend()

plt.grid(alpha=0.3)

plt.tight_layout()

plt.savefig(
    os.path.join(
        REPORT_DIR,
        "temporal_calibration_diagram.png"
    ),
    dpi=300
)

plt.close()


# ============================================================
# 12. SAVE TEST PREDICTIONS
# ============================================================

test_data[
    [
        "Customer ID",
        "cutoff_date",
        TARGET,
        "Raw_Probability",
        "Calibrated_Probability"
    ]
].to_csv(
    os.path.join(
        REPORT_DIR,
        "temporal_calibration_predictions.csv"
    ),
    index=False
)


# ============================================================
# 13. SAVE CALIBRATION FINDINGS
# ============================================================

findings = f"""# Temporal Calibration Analysis

## Objective

Evaluate whether probability calibration improves the
out-of-time reliability of the churn model.

## Method

A separate logistic regression model was trained using
the 30 June 2010 snapshot.

Platt scaling was fitted using the 30 September 2010
snapshot. The calibration mapping was then applied to
three subsequent, chronologically separated test windows.

No test-period labels were used during calibration.

Expected Calibration Error (ECE) was calculated using
10 quantile-based probability bins.

## Results

| Test cutoff | Raw Brier | Calibrated Brier | Raw ECE | Calibrated ECE |
|---|---:|---:|---:|---:|
"""

for _, row in results_df.iterrows():

    findings += (
        f"| {row['Cutoff_Date']} "
        f"| {row['Raw_Brier_Score']:.4f} "
        f"| {row['Calibrated_Brier_Score']:.4f} "
        f"| {row['Raw_ECE']:.4f} "
        f"| {row['Calibrated_ECE']:.4f} |\n"
    )


# Overall row is appended directly to the existing table.
findings += (
    f"| Overall | {overall_raw:.4f} "
    f"| {overall_calibrated:.4f} "
    f"| {overall_raw_ece:.4f} "
    f"| {overall_calibrated_ece:.4f} |\n\n"
)

findings += f"""## Interpretation

The calibration mapping was estimated using September 2010,
when the observed churn rate was approximately
{calibration_data[TARGET].mean():.1%}.

The combined future test population had a churn rate of
approximately {test_data[TARGET].mean():.1%}.

The overall Brier score changed from {overall_raw:.4f}
to {overall_calibrated:.4f}.

The overall ECE changed from {overall_raw_ece:.4f}
to {overall_calibrated_ece:.4f}.

ECE measures the weighted average difference between
observed churn frequency and predicted churn probability
across the probability bins. Lower values indicate better
calibration.

## Conclusion

"""

if overall_calibrated < overall_raw:

    findings += (
        "Temporal Platt scaling improved the overall Brier "
        "score in this experiment. The calibrated probabilities "
        "should still be assessed across individual test windows."
    )

else:

    findings += (
        "Temporal Platt scaling did not improve the overall "
        "Brier score in this experiment. The original, "
        "uncalibrated probabilities performed better on Brier "
        "score and are retained as the preferred outputs."
    )

if overall_calibrated_ece < overall_raw_ece:

    findings += (
        "\n\nHowever, the calibrated probabilities achieved "
        "a lower overall ECE. This indicates an improvement "
        "under the chosen ECE binning method, despite the "
        "Brier score result."
    )

elif overall_calibrated_ece > overall_raw_ece:

    findings += (
        "\n\nThe calibrated probabilities also had a higher "
        "overall ECE, indicating no improvement under either "
        "of the two calibration metrics."
    )

else:

    findings += (
        "\n\nThe overall ECE remained unchanged after calibration."
    )

findings += f"""

## Limitations

- ECE depends on the number and construction of probability bins.
- The calibration experiment uses a separate model-fitting
  window from the primary Part C model.
- Evaluation is based on three historical out-of-time windows.
- These metrics do not establish future calibration performance
  under different customer behaviour.

This experiment demonstrates why probability calibration
should be validated chronologically rather than assumed
to improve model reliability.
"""

with open(
    os.path.join(
        REPORT_DIR,
        "stretch_calibration_findings.md"
    ),
    "w",
    encoding="utf-8"
) as file:

    file.write(findings)


# ============================================================
# 14. FINAL SUMMARY
# ============================================================

print("\n========== CALIBRATION ANALYSIS COMPLETED ==========")

print("\nOVERALL CALIBRATION COMPARISON")

print(f"Raw Brier Score:        {overall_raw:.6f}")

print(f"Calibrated Brier Score: {overall_calibrated:.6f}")

print(f"Raw ECE:                {overall_raw_ece:.6f}")

print(f"Calibrated ECE:         {overall_calibrated_ece:.6f}")

print("\nGenerated files:")

print("1. reports/temporal_calibration_evaluation.csv")

print("2. reports/temporal_calibration_overall.csv")

print("3. reports/temporal_calibration_diagram.png")

print("4. reports/temporal_calibration_predictions.csv")

print("5. reports/stretch_calibration_findings.md")

print("\nOriginal Part C model remains unchanged.")

print("\nCalibration experiment completed successfully.")