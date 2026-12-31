# ============================================================
# RETENTION ECONOMICS
# STRETCH: PROFIT UNCERTAINTY AND BREAK-EVEN ANALYSIS
# ============================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path


# ============================================================
# 1. CONFIGURATION
# ============================================================

INPUT_PATH = Path(
    "data/processed/churn_model_test_predictions.parquet"
)

REPORT_DIR = Path("reports")

REPORT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

# Original Part D assumptions

RETENTION_COST_USD = 15.0

BASE_SAVE_RATE = 0.25

BASE_GROSS_MARGIN = 0.30

BUDGET_PERCENTAGE = 0.10

# Historical USD per GBP exchange rates.
# Retention cost is converted from USD into GBP.

GBP_USD_RATES = {
    "2010-12-31": 1.5655,
    "2011-03-31": 1.6030,
    "2011-06-30": 1.6056
}

# Bootstrap configuration

BOOTSTRAP_ITERATIONS = 2000

RANDOM_SEED = 42

# Break-even sensitivity ranges

SAVE_RATE_RANGE = np.arange(
    0.05,
    0.501,
    0.025
)

GROSS_MARGIN_RANGE = np.arange(
    0.10,
    0.601,
    0.025
)


# ============================================================
# 2. LOAD AND VALIDATE DATA
# ============================================================

print("\n========== LOADING TEST PREDICTIONS ==========")

df = pd.read_parquet(INPUT_PATH)

df["cutoff_date"] = pd.to_datetime(
    df["cutoff_date"]
)

print("Dataset shape:", df.shape)

required_columns = [
    "Customer ID",
    "cutoff_date",
    "churn_90d",
    "Recency",
    "Spend_Last_90D",
    "Model_Probability"
]

missing_columns = [
    column
    for column in required_columns
    if column not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Missing required columns: {missing_columns}"
    )

if df[required_columns].isnull().any().any():
    raise ValueError(
        "Missing values detected in required columns."
    )

if not df["churn_90d"].isin([0, 1]).all():
    raise ValueError("Invalid churn labels.")

if not df["Model_Probability"].between(0, 1).all():
    raise ValueError("Invalid model probabilities.")

if (df["Spend_Last_90D"] < 0).any():
    raise ValueError("Negative spending detected.")

if df.duplicated(
    ["Customer ID", "cutoff_date"]
).any():
    raise ValueError(
        "Duplicate customer-cutoff records detected."
    )

if not 0 < BASE_SAVE_RATE <= 1:
    raise ValueError("Invalid save rate.")

if not 0 < BASE_GROSS_MARGIN <= 1:
    raise ValueError("Invalid gross margin.")

if not 0 < BUDGET_PERCENTAGE <= 1:
    raise ValueError("Invalid budget percentage.")

print("Data validation passed.")


# ============================================================
# 3. POLICY DEFINITIONS
# ============================================================

POLICIES = [
    "A_Recency",
    "B_Churn_Probability",
    "C_Expected_Value"
]


def calculate_expected_value(
    data,
    save_rate,
    gross_margin,
    retention_cost_gbp
):

    return (
        data["Model_Probability"]
        * save_rate
        * gross_margin
        * data["Spend_Last_90D"]
        - retention_cost_gbp
    )


def select_customers(
    period,
    policy,
    save_rate,
    gross_margin,
    retention_cost_gbp
):

    period = period.copy()

    budget_count = max(
        1,
        int(
            np.floor(
                len(period) * BUDGET_PERCENTAGE
            )
        )
    )

    period["Expected_Net_Value"] = calculate_expected_value(
        period,
        save_rate,
        gross_margin,
        retention_cost_gbp
    )

    if policy == "A_Recency":

        ranked = period.sort_values(
            "Recency",
            ascending=False,
            kind="mergesort"
        )

    elif policy == "B_Churn_Probability":

        ranked = period.sort_values(
            "Model_Probability",
            ascending=False,
            kind="mergesort"
        )

    elif policy == "C_Expected_Value":

        ranked = period[
            period["Expected_Net_Value"] > 0
        ].sort_values(
            "Expected_Net_Value",
            ascending=False,
            kind="mergesort"
        )

    else:

        raise ValueError(
            f"Unknown policy: {policy}"
        )

    return ranked.head(budget_count)


def calculate_policy_profit(
    period,
    policy,
    save_rate,
    gross_margin,
    retention_cost_gbp
):

    selected = select_customers(
        period,
        policy,
        save_rate,
        gross_margin,
        retention_cost_gbp
    )

    if selected.empty:
        return 0.0

    profit = calculate_expected_value(
        selected,
        save_rate,
        gross_margin,
        retention_cost_gbp
    )

    return float(profit.sum())


# ============================================================
# 4. PREPARE CUTOFF DATA
# ============================================================

print("\n========== PREPARING TEST PERIODS ==========")

cutoffs = sorted(
    df["cutoff_date"].unique()
)

periods = {}

for cutoff in cutoffs:

    cutoff_string = pd.Timestamp(
        cutoff
    ).strftime("%Y-%m-%d")

    if cutoff_string not in GBP_USD_RATES:

        raise ValueError(
            f"Missing exchange rate for {cutoff_string}"
        )

    period = df[
        df["cutoff_date"] == cutoff
    ].copy()

    retention_cost_gbp = (
        RETENTION_COST_USD
        / GBP_USD_RATES[cutoff_string]
    )

    periods[cutoff_string] = {
        "data": period,
        "retention_cost_gbp": retention_cost_gbp
    }

    print(
        f"{cutoff_string}: "
        f"{len(period)} customers, "
        f"retention cost £{retention_cost_gbp:.4f}"
    )


# ============================================================
# 5. BASELINE POLICY PROFIT
# ============================================================

print("\n========== BASELINE POLICY PROFIT ==========")

baseline_results = []

for policy in POLICIES:

    total_profit = 0.0

    total_targeted = 0

    total_cost = 0.0

    for cutoff_string, information in periods.items():

        period = information["data"]

        retention_cost_gbp = information[
            "retention_cost_gbp"
        ]

        selected = select_customers(
            period,
            policy,
            BASE_SAVE_RATE,
            BASE_GROSS_MARGIN,
            retention_cost_gbp
        )

        profit = calculate_policy_profit(
            period,
            policy,
            BASE_SAVE_RATE,
            BASE_GROSS_MARGIN,
            retention_cost_gbp
        )

        total_profit += profit

        total_targeted += len(selected)

        total_cost += (
            len(selected) * retention_cost_gbp
        )

    roi = (
        total_profit / total_cost
        if total_cost > 0 else 0
    )

    baseline_results.append({

        "Policy": policy,

        "Targeted_Customers": total_targeted,

        "Total_Campaign_Cost_GBP": total_cost,

        "Expected_Net_Profit_GBP": total_profit,

        "Expected_ROI": roi

    })

baseline_df = pd.DataFrame(
    baseline_results
)

print(
    baseline_df.to_string(index=False)
)

baseline_df.to_csv(
    REPORT_DIR / "profit_baseline_summary.csv",
    index=False
)


# ============================================================
# 6. BOOTSTRAP PROFIT CONFIDENCE INTERVALS
# ============================================================

print("\n========== BOOTSTRAP PROFIT ANALYSIS ==========")

rng = np.random.default_rng(
    RANDOM_SEED
)

bootstrap_results = {
    policy: []
    for policy in POLICIES
}

# Stratified bootstrap:
# Resample customers independently within each cutoff.
#
# Every iteration repeats the original targeting policy
# and applies the budget separately to each cutoff.

for iteration in range(
    BOOTSTRAP_ITERATIONS
):

    iteration_profits = {
        policy: 0.0
        for policy in POLICIES
    }

    for cutoff_string, information in periods.items():

        period = information["data"]

        retention_cost_gbp = information[
            "retention_cost_gbp"
        ]

        sample_indices = rng.integers(
            low=0,
            high=len(period),
            size=len(period)
        )

        bootstrap_sample = (
            period.iloc[sample_indices]
            .reset_index(drop=True)
        )

        for policy in POLICIES:

            profit = calculate_policy_profit(
                bootstrap_sample,
                policy,
                BASE_SAVE_RATE,
                BASE_GROSS_MARGIN,
                retention_cost_gbp
            )

            iteration_profits[policy] += profit

    for policy in POLICIES:

        bootstrap_results[policy].append(
            iteration_profits[policy]
        )

    if (iteration + 1) % 250 == 0:

        print(
            f"Completed {iteration + 1}/"
            f"{BOOTSTRAP_ITERATIONS} iterations"
        )


# ============================================================
# 7. CONFIDENCE INTERVAL SUMMARY
# ============================================================

print("\n========== BOOTSTRAP RESULTS ==========")

confidence_results = []

for policy in POLICIES:

    profits = np.array(
        bootstrap_results[policy]
    )

    lower = np.percentile(
        profits,
        2.5
    )

    upper = np.percentile(
        profits,
        97.5
    )

    mean_profit = profits.mean()

    median_profit = np.median(
        profits
    )

    standard_deviation = profits.std(
        ddof=1
    )

    confidence_results.append({

        "Policy": policy,

        "Bootstrap_Mean_Profit_GBP": mean_profit,

        "Bootstrap_Median_Profit_GBP": median_profit,

        "Bootstrap_Std_GBP": standard_deviation,

        "CI_95_Lower_GBP": lower,

        "CI_95_Upper_GBP": upper,

        "Positive_Profit_Probability": np.mean(
            profits > 0
        )

    })

confidence_df = pd.DataFrame(
    confidence_results
)

print(
    confidence_df.to_string(index=False)
)

confidence_df.to_csv(
    REPORT_DIR / "bootstrap_profit_confidence_intervals.csv",
    index=False
)


# ============================================================
# 8. BOOTSTRAP PROFIT DISTRIBUTION CHART
# ============================================================

print("\n========== GENERATING BOOTSTRAP CHART ==========")

plt.figure(
    figsize=(11, 7)
)

for policy in POLICIES:

    plt.hist(
        bootstrap_results[policy],
        bins=45,
        alpha=0.45,
        label=policy
    )

plt.axvline(
    0,
    linestyle="--",
    linewidth=1.5,
    label="Break-even"
)

plt.xlabel(
    "Expected Campaign Net Profit (£)"
)

plt.ylabel(
    "Bootstrap Frequency"
)

plt.title(
    "Bootstrap Distribution of Campaign Profit"
)

plt.legend()

plt.grid(
    alpha=0.25
)

plt.tight_layout()

plt.savefig(
    REPORT_DIR / "bootstrap_profit_distribution.png",
    dpi=300
)

plt.close()


# ============================================================
# 9. BREAK-EVEN SENSITIVITY ANALYSIS
# ============================================================

print("\n========== BREAK-EVEN SENSITIVITY ANALYSIS ==========")

sensitivity_results = []

for save_rate in SAVE_RATE_RANGE:

    for gross_margin in GROSS_MARGIN_RANGE:

        for policy in POLICIES:

            total_profit = 0.0

            total_targeted = 0

            total_cost = 0.0

            for cutoff_string, information in periods.items():

                period = information["data"]

                retention_cost_gbp = information[
                    "retention_cost_gbp"
                ]

                selected = select_customers(
                    period,
                    policy,
                    save_rate,
                    gross_margin,
                    retention_cost_gbp
                )

                profit = calculate_policy_profit(
                    period,
                    policy,
                    save_rate,
                    gross_margin,
                    retention_cost_gbp
                )

                total_profit += profit

                total_targeted += len(selected)

                total_cost += (
                    len(selected)
                    * retention_cost_gbp
                )

            sensitivity_results.append({

                "Save_Rate": save_rate,

                "Gross_Margin": gross_margin,

                "Policy": policy,

                "Targeted_Customers": total_targeted,

                "Campaign_Cost_GBP": total_cost,

                "Expected_Net_Profit_GBP": total_profit

            })


sensitivity_df = pd.DataFrame(
    sensitivity_results
)

sensitivity_df.to_csv(
    REPORT_DIR / "break_even_profit_grid.csv",
    index=False
)


# ============================================================
# 10. CREATE POLICY C BREAK-EVEN HEATMAP
# ============================================================

print("\n========== GENERATING BREAK-EVEN HEATMAP ==========")

policy_c = sensitivity_df[
    sensitivity_df["Policy"] == "C_Expected_Value"
]

heatmap_data = policy_c.pivot(
    index="Gross_Margin",
    columns="Save_Rate",
    values="Expected_Net_Profit_GBP"
)

plt.figure(
    figsize=(13, 8)
)

image = plt.imshow(
    heatmap_data.values,
    aspect="auto",
    origin="lower",
    interpolation="nearest"
)

plt.colorbar(
    image,
    label="Expected Net Profit (£)"
)

plt.xticks(
    ticks=np.arange(len(heatmap_data.columns)),
    labels=[
        f"{value:.0%}"
        for value in heatmap_data.columns
    ],
    rotation=45
)

plt.yticks(
    ticks=np.arange(len(heatmap_data.index)),
    labels=[
        f"{value:.0%}"
        for value in heatmap_data.index
    ]
)

plt.xlabel(
    "Customer Save Rate"
)

plt.ylabel(
    "Gross Margin"
)

plt.title(
    "Policy C: Expected Profit Across Campaign Assumptions"
)

plt.tight_layout()

plt.savefig(
    REPORT_DIR / "break_even_heatmap.png",
    dpi=300
)

plt.close()


# ============================================================
# 11. FIND BASELINE SCENARIO
# ============================================================

baseline_scenario = policy_c[
    np.isclose(
        policy_c["Save_Rate"],
        BASE_SAVE_RATE
    )
    &
    np.isclose(
        policy_c["Gross_Margin"],
        BASE_GROSS_MARGIN
    )
]

if len(baseline_scenario) != 1:

    raise ValueError(
        "Could not identify the baseline sensitivity scenario."
    )

baseline_scenario_profit = float(
    baseline_scenario[
        "Expected_Net_Profit_GBP"
    ].iloc[0]
)


# ============================================================
# 12. GENERATE FINDINGS REPORT
# ============================================================

print("\n========== GENERATING FINDINGS REPORT ==========")

report_lines = [

    "# Profit Uncertainty and Break-even Analysis",

    "",

    "## Methodology",

    "",

    f"A stratified customer-level bootstrap was performed "
    f"with {BOOTSTRAP_ITERATIONS:,} iterations.",

    "Customers were resampled independently within each "
    "historical test cutoff.",

    "Each iteration repeated the targeting selection process "
    "and applied the original per-period budget constraint.",

    "",

    "The confidence intervals describe sampling variability "
    "conditional on the existing model predictions and "
    "campaign assumptions.",

    "",

    "They do not measure model estimation uncertainty, "
    "causal campaign effectiveness or uncertainty in the "
    "assumed save rate.",

    "",

    "## Bootstrap Results",

    "",

    confidence_df.to_string(index=False),

    "",

    "## Break-even Analysis",

    "",

    f"Baseline save rate: {BASE_SAVE_RATE:.0%}",

    f"Baseline gross margin: {BASE_GROSS_MARGIN:.0%}",

    f"Policy C baseline expected profit: "
    f"£{baseline_scenario_profit:,.2f}",

    "",

    "The heatmap shows how Policy C's expected campaign "
    "profit changes as save rate and gross margin vary.",

    "",

    "Policy C selection is recalculated under each scenario. "
    "Consequently, the number of selected customers can "
    "change across the heatmap.",

    "",

    "## Limitations",

    "",

    "- Bootstrap intervals are conditional on fixed model predictions.",

    "- The assumed save rate is not estimated from a randomised campaign.",

    "- Historical churn labels do not establish causal retention outcomes.",

    "- Results depend on the assumed retention cost, margin and currency conversion.",

    "- The analysis uses the three available out-of-time test windows.",

    "",

    "## Generated Outputs",

    "",

    "- bootstrap_profit_confidence_intervals.csv",

    "- bootstrap_profit_distribution.png",

    "- profit_baseline_summary.csv",

    "- break_even_profit_grid.csv",

    "- break_even_heatmap.png"

]

with open(
    REPORT_DIR / "stretch_profit_uncertainty_findings.md",
    "w",
    encoding="utf-8"
) as file:

    file.write(
        "\n".join(report_lines)
    )


# ============================================================
# 13. FINAL SUMMARY
# ============================================================

print("\n========== ANALYSIS COMPLETED ==========")

print("\nGenerated files:")

print("1. reports/profit_baseline_summary.csv")

print("2. reports/bootstrap_profit_confidence_intervals.csv")

print("3. reports/bootstrap_profit_distribution.png")

print("4. reports/break_even_profit_grid.csv")

print("5. reports/break_even_heatmap.png")

print("6. reports/stretch_profit_uncertainty_findings.md")

print("\nProfit uncertainty analysis completed successfully.")