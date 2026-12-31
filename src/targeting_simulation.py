
import pandas as pd
import numpy as np
from pathlib import Path


# =====================================================
# CONFIGURATION
# =====================================================

INPUT_PATH = Path(
    "data/processed/churn_model_test_predictions.parquet"
)

REPORT_DIR = Path("reports")
PROCESSED_DIR = Path("data/processed")

RETENTION_COST_USD = 15.0
GROSS_MARGIN = 0.30
SAVE_RATE = 0.25

BUDGET_PERCENTAGE = 0.10

# Historical GBP/USD rates:
# Number of USD per GBP.
# Used to convert the assignment's USD retention
# cost into GBP for comparison with retail spending.

GBP_USD_RATES = {
    "2010-12-31": 1.5655,
    "2011-03-31": 1.6030,
    "2011-06-30": 1.6056
}


# =====================================================
# LOAD DATA
# =====================================================

print("\n========== LOADING TEST PREDICTIONS ==========")

df = pd.read_parquet(INPUT_PATH)

print("Dataset shape:", df.shape)


# =====================================================
# VALIDATION
# =====================================================

required_columns = [
    "Customer ID",
    "cutoff_date",
    "churn_90d",
    "Recency",
    "Spend_Last_90D",
    "Model_Probability"
]

missing_columns = [
    col for col in required_columns
    if col not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Missing columns: {missing_columns}"
    )

if df[required_columns].isnull().any().any():
    raise ValueError("Missing values detected.")

if not df["churn_90d"].isin([0, 1]).all():
    raise ValueError("Invalid churn labels.")

if not df["Model_Probability"].between(0, 1).all():
    raise ValueError("Invalid model probabilities.")

if (df["Spend_Last_90D"] < 0).any():
    raise ValueError("Negative expected spending detected.")

if df.duplicated(
    ["Customer ID", "cutoff_date"]
).any():
    raise ValueError("Duplicate customer-cutoff records.")

if not 0 < SAVE_RATE <= 1:
    raise ValueError("Save rate must be between 0 and 1.")

if not 0 < GROSS_MARGIN <= 1:
    raise ValueError("Gross margin must be between 0 and 1.")

if RETENTION_COST_USD <= 0:
    raise ValueError("Retention cost must be positive.")

if not 0 < BUDGET_PERCENTAGE <= 1:
    raise ValueError("Budget percentage must be between 0 and 1.")


# =====================================================
# TARGETING SIMULATION
# =====================================================

all_results = []
all_selections = []

cutoffs = sorted(df["cutoff_date"].unique())

print("\n========== TARGETING SIMULATION ==========")

for cutoff in cutoffs:

    cutoff_string = pd.Timestamp(cutoff).strftime(
        "%Y-%m-%d"
    )

    if cutoff_string not in GBP_USD_RATES:
        raise ValueError(
            f"Missing exchange rate for {cutoff_string}"
        )

    period = df[
        df["cutoff_date"] == cutoff
    ].copy()

    period = period.reset_index(drop=True)

    total_customers = len(period)

    budget_count = max(
        1,
        int(np.floor(
            total_customers * BUDGET_PERCENTAGE
        ))
    )

    # -------------------------------------------------
    # CURRENCY CONVERSION
    # -------------------------------------------------

    gbp_usd_rate = GBP_USD_RATES[cutoff_string]

    retention_cost_gbp = (
        RETENTION_COST_USD / gbp_usd_rate
    )

    # -------------------------------------------------
    # EXPECTED NET VALUE
    # -------------------------------------------------

    period["Expected_Net_Value"] = (
        period["Model_Probability"]
        * SAVE_RATE
        * GROSS_MARGIN
        * period["Spend_Last_90D"]
        - retention_cost_gbp
    )

    print(f"\nCutoff: {cutoff_string}")
    print("Eligible customers:", total_customers)
    print("Targeting budget:", budget_count)
    print("GBP/USD rate:", gbp_usd_rate)

    print(
        f"Retention cost per customer: "
        f"£{retention_cost_gbp:.4f}"
    )

    # -------------------------------------------------
    # THREE TARGETING POLICIES
    # -------------------------------------------------

    policies = {

        # Policy A: Target customers with the highest
        # number of days since their last purchase.

        "A_Recency": period.sort_values(
            "Recency",
            ascending=False
        ),

        # Policy B: Target customers with the highest
        # predicted probability of churn.

        "B_Churn_Probability": period.sort_values(
            "Model_Probability",
            ascending=False
        ),

        # Policy C: Target customers with positive
        # expected net value, ranked from highest to lowest.

        "C_Expected_Value": period[
            period["Expected_Net_Value"] > 0
        ].sort_values(
            "Expected_Net_Value",
            ascending=False
        )

    }

    # -------------------------------------------------
    # EVALUATE EACH POLICY
    # -------------------------------------------------

    for policy_name, ranked in policies.items():

        selected = ranked.head(
            budget_count
        ).copy()

        selected["Policy"] = policy_name

        selected["Retention_Cost_GBP"] = (
            retention_cost_gbp
        )

        # Model-based expected profit.

        selected["Expected_Profit_GBP"] = (
            selected["Expected_Net_Value"]
        )

        # -------------------------------------------------
        # HISTORICAL LABEL-BASED PROFIT PROXY
        # -------------------------------------------------

        # This uses historical churn labels and the assumed
        # save rate. It is NOT actual realised campaign profit.
        #
        # No treatment/control experiment was conducted to
        # establish whether customers would actually be saved.

        selected["Historical_Label_Proxy_Profit_GBP"] = (
            selected["churn_90d"]
            * SAVE_RATE
            * GROSS_MARGIN
            * selected["Spend_Last_90D"]
            - retention_cost_gbp
        )

        # -------------------------------------------------
        # POLICY METRICS
        # -------------------------------------------------

        targeted_count = len(selected)

        total_cost = (
            targeted_count * retention_cost_gbp
        )

        expected_profit = (
            selected["Expected_Profit_GBP"].sum()
        )

        historical_label_proxy_profit = (
            selected[
                "Historical_Label_Proxy_Profit_GBP"
            ].sum()
        )

        expected_roi = (
            expected_profit / total_cost
            if total_cost > 0 else 0
        )

        historical_label_proxy_roi = (
            historical_label_proxy_profit / total_cost
            if total_cost > 0 else 0
        )

        actual_churn_rate = (
            selected["churn_90d"].mean()
            if targeted_count > 0 else 0
        )

        # -------------------------------------------------
        # STORE RESULTS
        # -------------------------------------------------

        result = {

            "Cutoff_Date": cutoff,

            "Policy": policy_name,

            "Eligible_Customers": total_customers,

            "Targeted_Customers": targeted_count,

            "Targeted_Churn_Rate": actual_churn_rate,

            "GBP_USD_Rate": gbp_usd_rate,

            "Retention_Cost_Per_Customer_GBP":
                retention_cost_gbp,

            "Total_Retention_Cost_GBP": total_cost,

            "Expected_Net_Profit_GBP": expected_profit,

            "Historical_Label_Proxy_Profit_GBP":
                historical_label_proxy_profit,

            "Expected_ROI": expected_roi,

            "Historical_Label_Proxy_ROI":
                historical_label_proxy_roi

        }

        all_results.append(result)

        all_selections.append(selected)

        print(
            f"{policy_name}: "
            f"Customers={targeted_count}, "
            f"Expected Profit=£{expected_profit:.2f}, "
            f"Historical Label Proxy="
            f"£{historical_label_proxy_profit:.2f}, "
            f"Expected ROI={expected_roi:.4f}"
        )


# =====================================================
# SAVE RESULTS
# =====================================================

REPORT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

PROCESSED_DIR.mkdir(
    parents=True,
    exist_ok=True
)

results_df = pd.DataFrame(
    all_results
)

selections_df = pd.concat(
    all_selections,
    ignore_index=True
)

results_df.to_csv(
    REPORT_DIR / "targeting_policy_comparison.csv",
    index=False
)

selections_df.to_parquet(
    PROCESSED_DIR / "targeting_customer_selections.parquet",
    index=False
)

selections_df.to_csv(
    PROCESSED_DIR / "targeting_customer_selections.csv",
    index=False
)


# =====================================================
# FINAL POLICY COMPARISON
# =====================================================

print("\n========== FINAL POLICY COMPARISON ==========")

print(
    results_df.to_string(index=False)
)


# =====================================================
# TOTAL RESULTS BY POLICY
# =====================================================

print("\n========== TOTAL RESULTS BY POLICY ==========")

summary = results_df.groupby("Policy")[
    [
        "Targeted_Customers",
        "Total_Retention_Cost_GBP",
        "Expected_Net_Profit_GBP",
        "Historical_Label_Proxy_Profit_GBP"
    ]
].sum()

print(
    summary.to_string()
)


# =====================================================
# GENERATED FILES
# =====================================================

print("\nGenerated files:")

print(
    "1. reports/targeting_policy_comparison.csv"
)

print(
    "2. data/processed/targeting_customer_selections.parquet"
)

print(
    "3. data/processed/targeting_customer_selections.csv"
)

print("\nPart D simulation completed successfully.")