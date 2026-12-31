
# ============================================================
# RETENTION ECONOMICS
# STRETCH: POPULATION AND FEATURE DRIFT ANALYSIS
# ============================================================

import os

import numpy as np
import pandas as pd

import matplotlib.pyplot as plt

from scipy.stats import ks_2samp


# ============================================================
# 1. CONFIGURATION
# ============================================================

DATA_PATH = "data/processed/historical_churn_dataset.parquet"

REPORT_DIR = "reports"

os.makedirs(REPORT_DIR, exist_ok=True)

TRAIN_CUTOFFS = [
    "2010-06-30",
    "2010-09-30"
]

TEST_CUTOFFS = [
    "2010-12-31",
    "2011-03-31",
    "2011-06-30"
]

Q4_CUTOFF = "2010-12-31"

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

EPSILON = 1e-6

PSI_BINS = 10


# ============================================================
# 2. LOAD DATA
# ============================================================

print("\n========== LOADING DATA ==========")

df = pd.read_parquet(DATA_PATH)

df["cutoff_date"] = pd.to_datetime(df["cutoff_date"])

missing_features = [
    feature
    for feature in FEATURES
    if feature not in df.columns
]

assert not missing_features, (
    f"Missing features: {missing_features}"
)

train = df[
    df["cutoff_date"].isin(pd.to_datetime(TRAIN_CUTOFFS))
].copy()

test = df[
    df["cutoff_date"].isin(pd.to_datetime(TEST_CUTOFFS))
].copy()

assert len(train) > 0
assert len(test) > 0

assert train["cutoff_date"].max() < test["cutoff_date"].min()

print("Training population:", len(train))
print("Testing population:", len(test))

print("Training churn rate:", round(train["churn_90d"].mean(), 4))
print("Testing churn rate:", round(test["churn_90d"].mean(), 4))


# ============================================================
# 3. PSI CALCULATION
# ============================================================

def calculate_psi(reference, comparison, bins=10):

    reference = pd.Series(reference).dropna().astype(float)
    comparison = pd.Series(comparison).dropna().astype(float)

    if len(reference) == 0 or len(comparison) == 0:
        return np.nan

    # Use reference population quantiles.
    quantiles = np.linspace(0, 1, bins + 1)

    edges = np.unique(
        np.quantile(reference, quantiles)
    )

    # Constant or near-constant feature.
    if len(edges) < 2:
        return 0.0

    # Extend boundaries to include all comparison observations.
    edges[0] = -np.inf
    edges[-1] = np.inf

    reference_counts, _ = np.histogram(
        reference,
        bins=edges
    )

    comparison_counts, _ = np.histogram(
        comparison,
        bins=edges
    )

    reference_pct = reference_counts / len(reference)

    comparison_pct = comparison_counts / len(comparison)

    reference_pct = np.clip(
        reference_pct,
        EPSILON,
        None
    )

    comparison_pct = np.clip(
        comparison_pct,
        EPSILON,
        None
    )

    psi = np.sum(
        (comparison_pct - reference_pct)
        * np.log(comparison_pct / reference_pct)
    )

    return float(psi)


# ============================================================
# 4. DRIFT SEVERITY
# ============================================================

def classify_psi(psi):

    if pd.isna(psi):
        return "Unavailable"

    if psi < 0.10:
        return "Low"

    elif psi < 0.25:
        return "Moderate"

    return "High"


def classify_ks(ks_statistic):

    if pd.isna(ks_statistic):
        return "Unavailable"

    if ks_statistic < 0.10:
        return "Low"

    elif ks_statistic < 0.20:
        return "Moderate"

    return "High"


# ============================================================
# 5. FEATURE DRIFT COMPARISON
# ============================================================

def compare_populations(
    reference,
    comparison,
    comparison_name
):

    results = []

    for feature in FEATURES:

        reference_values = (
            reference[feature]
            .dropna()
            .astype(float)
        )

        comparison_values = (
            comparison[feature]
            .dropna()
            .astype(float)
        )

        psi = calculate_psi(
            reference_values,
            comparison_values,
            bins=PSI_BINS
        )

        if (
            len(reference_values) > 0
            and len(comparison_values) > 0
        ):

            ks_result = ks_2samp(
                reference_values,
                comparison_values
            )

            ks_statistic = float(ks_result.statistic)

            ks_pvalue = float(ks_result.pvalue)

        else:

            ks_statistic = np.nan

            ks_pvalue = np.nan

        results.append({

            "Comparison": comparison_name,

            "Feature": feature,

            "Reference_Mean": reference_values.mean(),

            "Comparison_Mean": comparison_values.mean(),

            "Reference_Median": reference_values.median(),

            "Comparison_Median": comparison_values.median(),

            "PSI": psi,

            "PSI_Severity": classify_psi(psi),

            "KS_Statistic": ks_statistic,

            "KS_PValue": ks_pvalue,

            "KS_Severity": classify_ks(ks_statistic),

            "Reference_Count": len(reference_values),

            "Comparison_Count": len(comparison_values)

        })

    return results


# ============================================================
# 6. TEMPORAL DRIFT ANALYSIS
# ============================================================

print("\n========== TEMPORAL FEATURE DRIFT ==========")

temporal_results = []

for cutoff in TEST_CUTOFFS:

    comparison = test[
        test["cutoff_date"] == pd.Timestamp(cutoff)
    ]

    print(f"\nComparing training against {cutoff}")

    cutoff_results = compare_populations(
        train,
        comparison,
        f"Training vs {cutoff}"
    )

    temporal_results.extend(cutoff_results)


temporal_df = pd.DataFrame(temporal_results)

temporal_df.to_csv(
    os.path.join(
        REPORT_DIR,
        "temporal_feature_drift.csv"
    ),
    index=False
)

print("\nTemporal drift summary:")

print(
    temporal_df[
        [
            "Comparison",
            "Feature",
            "PSI",
            "PSI_Severity",
            "KS_Statistic",
            "KS_PValue",
            "KS_Severity"
        ]
    ].to_string(index=False)
)


# ============================================================
# 7. Q4 VS NON-Q4 ANALYSIS
# ============================================================

print("\n========== Q4 VS NON-Q4 FEATURE DRIFT ==========")

q4_data = df[
    df["cutoff_date"] == pd.Timestamp(Q4_CUTOFF)
].copy()

non_q4_data = df[
    df["cutoff_date"] != pd.Timestamp(Q4_CUTOFF)
].copy()

print("Q4 snapshot records:", len(q4_data))

print("Non-Q4 snapshot records:", len(non_q4_data))

q4_results = compare_populations(
    non_q4_data,
    q4_data,
    "Non-Q4 vs Q4 2010"
)

q4_df = pd.DataFrame(q4_results)

q4_df.to_csv(
    os.path.join(
        REPORT_DIR,
        "q4_feature_drift.csv"
    ),
    index=False
)

print("\nQ4 drift summary:")

print(
    q4_df[
        [
            "Feature",
            "PSI",
            "PSI_Severity",
            "KS_Statistic",
            "KS_PValue",
            "KS_Severity"
        ]
    ].to_string(index=False)
)


# ============================================================
# 8. CREATE COMBINED REPORT
# ============================================================

combined_df = pd.concat(
    [
        temporal_df,
        q4_df
    ],
    ignore_index=True
)

combined_df.to_csv(
    os.path.join(
        REPORT_DIR,
        "complete_drift_analysis.csv"
    ),
    index=False
)


# ============================================================
# 9. VISUALISE TEMPORAL PSI
# ============================================================

print("\n========== GENERATING DRIFT CHARTS ==========")

psi_pivot = temporal_df.pivot(
    index="Feature",
    columns="Comparison",
    values="PSI"
)

ax = psi_pivot.plot(
    kind="bar",
    figsize=(14, 7)
)

ax.axhline(
    0.10,
    linestyle="--",
    label="Moderate drift threshold"
)

ax.axhline(
    0.25,
    linestyle=":",
    label="High drift threshold"
)

plt.title("Feature Population Stability Across Test Windows")

plt.xlabel("Customer Behaviour Feature")

plt.ylabel("Population Stability Index")

plt.xticks(rotation=45, ha="right")

plt.legend()

plt.grid(
    axis="y",
    alpha=0.3
)

plt.tight_layout()

plt.savefig(
    os.path.join(
        REPORT_DIR,
        "temporal_psi_drift.png"
    ),
    dpi=300
)

plt.close()


# ============================================================
# 10. VISUALISE Q4 PSI
# ============================================================

plt.figure(figsize=(12, 6))

plt.bar(
    q4_df["Feature"],
    q4_df["PSI"]
)

plt.axhline(
    0.10,
    linestyle="--",
    label="Moderate drift threshold"
)

plt.axhline(
    0.25,
    linestyle=":",
    label="High drift threshold"
)

plt.title("Q4 vs Non-Q4 Customer Feature Drift")

plt.xlabel("Customer Behaviour Feature")

plt.ylabel("Population Stability Index")

plt.xticks(
    rotation=45,
    ha="right"
)

plt.legend()

plt.grid(
    axis="y",
    alpha=0.3
)

plt.tight_layout()

plt.savefig(
    os.path.join(
        REPORT_DIR,
        "q4_psi_drift.png"
    ),
    dpi=300
)

plt.close()


# ============================================================
# 11. FINAL SUMMARY
# ============================================================

print("\n========== DRIFT ANALYSIS COMPLETED ==========")

print("\nGenerated files:")

print("1. reports/temporal_feature_drift.csv")

print("2. reports/q4_feature_drift.csv")

print("3. reports/complete_drift_analysis.csv")

print("4. reports/temporal_psi_drift.png")

print("5. reports/q4_psi_drift.png")

print("\nPSI interpretation:")

print("Below 0.10  : Low drift")

print("0.10 - 0.25 : Moderate drift")

print("Above 0.25  : High drift")

print("\nKS interpretation:")

print("Below 0.10  : Low distribution difference")

print("0.10 - 0.20 : Moderate distribution difference")

print("Above 0.20  : High distribution difference")

print(
    "\nNote: PSI and KS thresholds are descriptive "
    "heuristics, not universal statistical cut-offs."
)

print(
    "\nQ4 comparison uses the December 2010 snapshot "
    "against the available non-Q4 snapshots."
)

print("Drift analysis completed successfully.")