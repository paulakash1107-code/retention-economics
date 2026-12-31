import pandas as pd
import numpy as np
from pathlib import Path


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parent.parent

TRANSACTIONS_PATH = (
    ROOT / "data" / "processed" / "clean_transactions.parquet"
)

SNAPSHOTS_PATH = (
    ROOT / "data" / "processed" / "historical_churn_dataset.parquet"
)

REPORT_PATH = (
    ROOT / "reports" / "temporal_backtest_validation.csv"
)

SUMMARY_PATH = (
    ROOT / "reports" / "temporal_backtest_validation_summary.csv"
)

OBSERVATION_DAYS = 365
PREDICTION_DAYS = 90


# ============================================================
# LOAD DATA
# ============================================================

print("\nLoading transaction and snapshot datasets...")

transactions = pd.read_parquet(TRANSACTIONS_PATH)
snapshots = pd.read_parquet(SNAPSHOTS_PATH)

transactions["InvoiceDate"] = pd.to_datetime(
    transactions["InvoiceDate"]
)

snapshots["cutoff_date"] = pd.to_datetime(
    snapshots["cutoff_date"]
)

print(f"Transactions: {len(transactions):,}")
print(f"Customer snapshots: {len(snapshots):,}")


# ============================================================
# VALIDATION
# ============================================================

results = []

cutoffs = sorted(snapshots["cutoff_date"].unique())

for cutoff in cutoffs:

    cutoff = pd.Timestamp(cutoff).normalize()

    print("\n" + "=" * 65)
    print(f"VALIDATING CUTOFF: {cutoff.date()}")
    print("=" * 65)

    history_end = cutoff + pd.Timedelta(days=1)

    history_start = (
        history_end - pd.Timedelta(days=OBSERVATION_DAYS)
    )

    future_end = (
        history_end + pd.Timedelta(days=PREDICTION_DAYS)
    )

    snapshot = snapshots[
        snapshots["cutoff_date"] == cutoff
    ].copy()

    # --------------------------------------------------------
    # 1. RECONSTRUCT HISTORICAL ELIGIBILITY
    # --------------------------------------------------------

    history = transactions[
        (transactions["InvoiceDate"] >= history_start) &
        (transactions["InvoiceDate"] < history_end)
    ]

    eligible_customers = set(
        history["Customer ID"].dropna().unique()
    )

    snapshot_customers = set(
        snapshot["Customer ID"].unique()
    )

    eligibility_pass = snapshot_customers.issubset(
        eligible_customers
    )

    # --------------------------------------------------------
    # 2. VERIFY HISTORICAL FEATURE DATES
    # --------------------------------------------------------

    date_pass = (
        (
            snapshot["First_Purchase"] >= history_start
        ).all()
        and
        (
            snapshot["Last_Purchase"] < history_end
        ).all()
    )

    # --------------------------------------------------------
    # 3. RECONSTRUCT FUTURE PURCHASES
    # --------------------------------------------------------

    future = transactions[
        (transactions["InvoiceDate"] >= history_end) &
        (transactions["InvoiceDate"] < future_end)
    ]

    future_customers = set(
        future["Customer ID"].dropna().unique()
    )

    # --------------------------------------------------------
    # 4. INDEPENDENTLY RECONSTRUCT CHURN LABELS
    # --------------------------------------------------------

    expected_labels = (
        ~snapshot["Customer ID"].isin(future_customers)
    ).astype(int)

    actual_labels = snapshot["churn_90d"].astype(int)

    label_mismatches = int(
        (expected_labels != actual_labels).sum()
    )

    labels_pass = label_mismatches == 0

    # --------------------------------------------------------
    # 5. VERIFY COMPLETE PREDICTION WINDOW
    # --------------------------------------------------------

    prediction_complete = (
        transactions["InvoiceDate"].max() >=
        future_end - pd.Timedelta(seconds=1)
    )

    # --------------------------------------------------------
    # 6. DUPLICATE CUSTOMER CHECK
    # --------------------------------------------------------

    duplicate_customers = int(
        snapshot["Customer ID"].duplicated().sum()
    )

    duplicates_pass = duplicate_customers == 0

    # --------------------------------------------------------
    # RESULTS
    # --------------------------------------------------------

    result = {
        "cutoff_date": cutoff.date(),

        "customers": len(snapshot),

        "historical_transactions": len(history),

        "future_transactions": len(future),

        "eligible_customer_count": len(eligible_customers),

        "eligibility_check": eligibility_pass,

        "historical_date_check": date_pass,

        "label_check": labels_pass,

        "label_mismatches": label_mismatches,

        "prediction_window_complete": prediction_complete,

        "duplicate_customer_check": duplicates_pass,

        "overall_pass": all([
            eligibility_pass,
            date_pass,
            labels_pass,
            prediction_complete,
            duplicates_pass
        ])
    }

    results.append(result)

    print(f"Snapshot customers: {len(snapshot):,}")
    print(f"Eligible customers in source: {len(eligible_customers):,}")
    print(f"Future transactions: {len(future):,}")

    print(f"Eligibility check: {eligibility_pass}")
    print(f"Historical date check: {date_pass}")
    print(f"Label check: {labels_pass}")
    print(f"Label mismatches: {label_mismatches}")
    print(f"Prediction window complete: {prediction_complete}")
    print(f"Duplicate customer check: {duplicates_pass}")

    print(f"OVERALL: {result['overall_pass']}")


# ============================================================
# SAVE REPORTS
# ============================================================

report = pd.DataFrame(results)

report.to_csv(REPORT_PATH, index=False)

summary = pd.DataFrame([{
    "Total_Cutoffs": len(report),

    "Total_Snapshot_Records": len(snapshots),

    "Cutoffs_Passed": int(report["overall_pass"].sum()),

    "Cutoffs_Failed": int((~report["overall_pass"]).sum()),

    "Total_Label_Mismatches": int(
        report["label_mismatches"].sum()
    ),

    "All_Passed": bool(report["overall_pass"].all())
}])

summary.to_csv(SUMMARY_PATH, index=False)


# ============================================================
# FINAL OUTPUT
# ============================================================

print("\n" + "=" * 65)
print("INDEPENDENT TEMPORAL VALIDATION SUMMARY")
print("=" * 65)

print(report.to_string(index=False))

print("\nSUMMARY:")
print(summary.to_string(index=False))

print("\nReports saved:")
print(REPORT_PATH)
print(SUMMARY_PATH)

if not report["overall_pass"].all():
    raise AssertionError(
        "Temporal validation failed. Inspect the generated reports."
    )

print("\nALL INDEPENDENT TEMPORAL VALIDATION CHECKS PASSED.")