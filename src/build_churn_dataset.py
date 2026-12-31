from pathlib import Path
import pandas as pd
import numpy as np
from leakage_utils import (
    validate_snapshot_dataset,
    exclude_late_cancelled_purchases
)


# ============================================================
# 1. CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = (
    PROJECT_ROOT / "data" / "processed" / "clean_transactions.parquet"
)

CANCELLATION_PATH = (
    PROJECT_ROOT / "reports" / "cancellation_matching_details.csv"
)

OUTPUT_DIR = PROJECT_ROOT / "data" / "processed"
REPORT_DIR = PROJECT_ROOT / "reports"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

CUTOFF_DATES = [
    "2010-06-30",
    "2010-09-30",
    "2010-12-31",
    "2011-03-31",
    "2011-06-30"
]

OBSERVATION_DAYS = 365
PREDICTION_DAYS = 90


# ============================================================
# 2. LOAD CLEAN TRANSACTION DATA
# ============================================================

print("\nLoading cleaned transaction dataset...")

df = pd.read_parquet(DATA_PATH)

df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])

df["Customer ID"] = pd.to_numeric(
    df["Customer ID"], errors="coerce"
)

df["Quantity"] = pd.to_numeric(
    df["Quantity"], errors="coerce"
)

df["Price"] = pd.to_numeric(
    df["Price"], errors="coerce"
)

df = df[
    (df["Customer ID"].notna()) &
    (df["InvoiceDate"].notna()) &
    (df["Quantity"] > 0) &
    (df["Price"] >= 0)
].copy()

df["Customer ID"] = df["Customer ID"].astype(int)

df["Revenue"] = df["Quantity"] * df["Price"]

print(f"Transactions loaded: {len(df):,}")
print(f"Unique customers: {df['Customer ID'].nunique():,}")


# ============================================================
# 3. LOAD CANDIDATE CANCELLATION MATCHES
# ============================================================

print("\nLoading cancellation matching records...")

cancellations = pd.read_csv(CANCELLATION_PATH)

cancellations["Cancellation_Date"] = pd.to_datetime(
    cancellations["Cancellation_Date"]
)

cancellations["Candidate_Purchase_Date"] = pd.to_datetime(
    cancellations["Candidate_Purchase_Date"]
)

# Only unique candidate matches are used.
# Ambiguous and unmatched records are not treated as confirmed matches.

cancellations = cancellations[
    cancellations["Match_Status"] == "UNIQUE_MATCH"
].copy()

print(
    "Unique candidate cancellation records:",
    len(cancellations)
)


# ============================================================
# 4. NORMALISE PURCHASE-LINE MATCHING KEYS
# ============================================================

def normalise_invoice(series):

    return (
        pd.to_numeric(series, errors="coerce")
        .astype("Int64")
        .astype("string")
    )


# Temporary matching columns in purchase dataset.

df["_Invoice_Key"] = normalise_invoice(df["Invoice"])

df["_Stock_Key"] = df["StockCode"].astype("string").str.strip()

df["_Quantity_Key"] = pd.to_numeric(
    df["Quantity"], errors="coerce"
)

df["_Price_Key"] = pd.to_numeric(
    df["Price"], errors="coerce"
).round(2)

df["_Customer_Key"] = df["Customer ID"].astype("Int64")

df["_Date_Key"] = df["InvoiceDate"]


# Equivalent keys in cancellation dataset.

cancellations["_Invoice_Key"] = normalise_invoice(
    cancellations["Candidate_Purchase_Invoice"]
)

cancellations["_Stock_Key"] = (
    cancellations["StockCode"].astype("string").str.strip()
)

cancellations["_Quantity_Key"] = pd.to_numeric(
    cancellations["Quantity_Cancelled"],
    errors="coerce"
)

cancellations["_Price_Key"] = pd.to_numeric(
    cancellations["Price"], errors="coerce"
).round(2)

cancellations["_Customer_Key"] = pd.to_numeric(
    cancellations["Customer_ID"], errors="coerce"
).astype("Int64")

cancellations["_Date_Key"] = (
    cancellations["Candidate_Purchase_Date"]
)


PURCHASE_KEYS = [
    "_Invoice_Key",
    "_Customer_Key",
    "_Stock_Key",
    "_Quantity_Key",
    "_Price_Key",
    "_Date_Key"
]


# Keep only matching keys and cancellation date.

cancellation_lookup = cancellations[
    PURCHASE_KEYS + ["Cancellation_Date"]
].copy()

# Remove repeated references to the same purchase line.
# If multiple cancellation records point to one purchase line,
# the purchase line is still flagged as potentially cancelled.

cancellation_lookup = cancellation_lookup.drop_duplicates(
    subset=PURCHASE_KEYS + ["Cancellation_Date"]
)

print(
    "Candidate cancellation purchase-line records:",
    len(cancellation_lookup)
)


# ============================================================
# 5. BUILD CUSTOMER SNAPSHOTS
# ============================================================

all_snapshots = []

snapshot_summaries = []

cancellation_summaries = []


for cutoff in CUTOFF_DATES:

    print("\n" + "=" * 60)
    print(f"PROCESSING CUTOFF: {cutoff}")
    print("=" * 60)

    cutoff_day = pd.Timestamp(cutoff).normalize()

    # Exclusive boundary: midnight after cutoff date.

    history_end = cutoff_day + pd.Timedelta(days=1)

    history_start = (
        history_end - pd.Timedelta(days=OBSERVATION_DAYS)
    )

    future_end = (
        history_end + pd.Timedelta(days=PREDICTION_DAYS)
    )


    # --------------------------------------------------------
    # 5A. HISTORICAL OBSERVATION WINDOW
    # --------------------------------------------------------

    history = df[
        (df["InvoiceDate"] >= history_start) &
        (df["InvoiceDate"] < history_end)
    ].copy()

    original_history_count = len(history)

    print(
        f"Historical transactions before cancellation filter: "
        f"{original_history_count:,}"
    )


    # --------------------------------------------------------
    # 5B. IDENTIFY POTENTIAL LATE CANCELLATIONS
    # --------------------------------------------------------

    late_cancellations = cancellation_lookup[
        (
            cancellation_lookup["_Date_Key"] < history_end
        ) &
        (
            cancellation_lookup["Cancellation_Date"] >= history_end
        )
    ].copy()

    # Only candidate purchases inside the current observation
    # window can affect this historical snapshot.

    late_cancellations = late_cancellations[
        late_cancellations["_Date_Key"] >= history_start
    ]

    late_purchase_keys = late_cancellations[
        PURCHASE_KEYS
    ].drop_duplicates()

    # Remove candidate purchase lines cancelled after the cutoff.
    # This helper is also directly covered by a unit test.
    history, excluded_late = exclude_late_cancelled_purchases(
        history=history,
        late_purchase_keys=late_purchase_keys,
        purchase_keys=PURCHASE_KEYS
    )

    print(
        "Potentially cancelled historical transactions excluded:",
        f"{excluded_late:,}"
    )

    print(
        f"Historical transactions after cancellation filter: "
        f"{len(history):,}"
    )

    cancellation_summaries.append({

        "cutoff_date": cutoff_day,

        "historical_transactions_before_filter":
            original_history_count,

        "potentially_cancelled_transactions_excluded":
            excluded_late,

        "historical_transactions_after_filter":
            len(history),

        "candidate_cancellation_lines":
            len(late_purchase_keys)

    })


    # Remove temporary matching columns.




    # --------------------------------------------------------
    # 5C. ELIGIBLE CUSTOMERS
    # --------------------------------------------------------

    eligible_customers = history["Customer ID"].unique()

    print(
        f"Eligible customers: {len(eligible_customers):,}"
    )


    # --------------------------------------------------------
    # 5D. CUSTOMER-LEVEL FEATURES
    # --------------------------------------------------------

    customer_features = history.groupby(
        "Customer ID"
    ).agg(

        Frequency=("Invoice", "nunique"),

        Monetary=("Revenue", "sum"),

        Total_Quantity=("Quantity", "sum"),

        Unique_Products=("StockCode", "nunique"),

        First_Purchase=("InvoiceDate", "min"),

        Last_Purchase=("InvoiceDate", "max")

    ).reset_index()


    # Recency

    customer_features["Recency"] = (
        cutoff_day -
        customer_features["Last_Purchase"].dt.normalize()
    ).dt.days


    # Average order value

    customer_features["Average_Order_Value"] = (
        customer_features["Monetary"] /
        customer_features["Frequency"]
    )


    # Days since first purchase observed in this window

    customer_features["Customer_Age_Days"] = (
        cutoff_day -
        customer_features["First_Purchase"].dt.normalize()
    ).dt.days


    # --------------------------------------------------------
    # 5E. RECENT PURCHASE BEHAVIOUR
    # --------------------------------------------------------

    for days in [30, 90, 365]:

        window_start = (
            history_end - pd.Timedelta(days=days)
        )

        recent_transactions = history[
            history["InvoiceDate"] >= window_start
        ]

        recent_features = recent_transactions.groupby(
            "Customer ID"
        ).agg(

            Orders=("Invoice", "nunique"),

            Spend=("Revenue", "sum")

        ).reset_index()

        recent_features = recent_features.rename(
            columns={
                "Orders": f"Orders_Last_{days}D",
                "Spend": f"Spend_Last_{days}D"
            }
        )

        customer_features = customer_features.merge(
            recent_features,
            on="Customer ID",
            how="left"
        )


    recent_columns = [
        "Orders_Last_30D",
        "Spend_Last_30D",
        "Orders_Last_90D",
        "Spend_Last_90D",
        "Orders_Last_365D",
        "Spend_Last_365D"
    ]

    customer_features[recent_columns] = (
        customer_features[recent_columns].fillna(0)
    )


    # --------------------------------------------------------
    # 5F. FUTURE PURCHASE WINDOW: CHURN LABEL
    # --------------------------------------------------------

    future = df[
        (df["InvoiceDate"] >= history_end) &
        (df["InvoiceDate"] < future_end)
    ].copy()

    future_customers = set(
        future["Customer ID"].unique()
    )

    # Churn = 1 if no purchase occurs in the next 90 days.

    customer_features["churn_90d"] = (
        ~customer_features["Customer ID"].isin(
            future_customers
        )
    ).astype(int)

    customer_features["cutoff_date"] = cutoff_day


    # --------------------------------------------------------
    # 5G. DATA VALIDATION
    # --------------------------------------------------------

    assert customer_features["Customer ID"].is_unique

    assert (customer_features["Recency"] >= 0).all()

    assert customer_features["churn_90d"].isin([0, 1]).all()

    assert (
        customer_features["Last_Purchase"] < history_end
    ).all()

    assert (
        future["InvoiceDate"] >= history_end
    ).all()

    assert (
        future["InvoiceDate"] < future_end
    ).all()

    # Verify no matched late-cancelled purchase line remains.

    if len(late_purchase_keys) > 0:

        remaining_matches = history.merge(
            late_purchase_keys,
            on=PURCHASE_KEYS,
            how="inner"
        )

        assert len(remaining_matches) == 0, (
            "Potentially cancelled purchase remains in history!"
        )
    # Remove temporary matching columns after the cancellation
    # validation. They are not customer features.
    history = history.drop(
        columns=[
            "_Invoice_Key",
            "_Stock_Key",
            "_Quantity_Key",
            "_Price_Key",
            "_Customer_Key",
            "_Date_Key"
        ],
        errors="ignore"
    )


    # --------------------------------------------------------
    # 5H. SNAPSHOT SUMMARY
    # --------------------------------------------------------

    total_customers = len(customer_features)

    churned_customers = int(
        customer_features["churn_90d"].sum()
    )

    retained_customers = (
        total_customers - churned_customers
    )

    churn_rate = (
        churned_customers / total_customers
        if total_customers > 0 else 0
    )

    snapshot_summaries.append({

        "cutoff_date": cutoff_day,

        "customers": total_customers,

        "churned_customers": churned_customers,

        "retained_customers": retained_customers,

        "churn_rate": churn_rate,

        "average_recency":
            customer_features["Recency"].mean(),

        "average_spend":
            customer_features["Monetary"].mean(),

        "average_frequency":
            customer_features["Frequency"].mean(),

        "historical_transactions": len(history),

        "future_transactions": len(future)

    })

    print(f"Churned customers: {churned_customers:,}")

    print(f"Retained customers: {retained_customers:,}")

    print(f"Churn rate: {churn_rate:.2%}")

    all_snapshots.append(customer_features)


# ============================================================
# 6. COMBINE ALL SNAPSHOTS
# ============================================================

print("\nCombining all customer snapshots...")

churn_dataset = pd.concat(
    all_snapshots,
    ignore_index=True
)

churn_dataset = churn_dataset.sort_values(
    ["cutoff_date", "Customer ID"]
).reset_index(drop=True)


# ============================================================
# 7. FINAL DATASET VALIDATION
# ============================================================

print("\nRunning final validation checks...")

assert churn_dataset["Customer ID"].notna().all()

assert churn_dataset["cutoff_date"].notna().all()

assert churn_dataset["churn_90d"].isin([0, 1]).all()

assert not churn_dataset.duplicated(
    subset=["Customer ID", "cutoff_date"]
).any()

assert (
    churn_dataset["Last_Purchase"] <
    churn_dataset["cutoff_date"] + pd.Timedelta(days=1)
).all()

# Reusable temporal and structural validation.
validate_snapshot_dataset(churn_dataset)

print("All validation checks passed.")


# ============================================================
# 8. SAVE DATASETS
# ============================================================

parquet_path = (
    OUTPUT_DIR / "historical_churn_dataset.parquet"
)

csv_path = (
    OUTPUT_DIR / "historical_churn_dataset.csv"
)

churn_dataset.to_parquet(
    parquet_path,
    index=False
)

churn_dataset.to_csv(
    csv_path,
    index=False
)

print("\nChurn dataset saved successfully.")


# ============================================================
# 9. SAVE SNAPSHOT SUMMARY
# ============================================================

summary_df = pd.DataFrame(snapshot_summaries)

summary_path = (
    REPORT_DIR / "churn_snapshot_summary.csv"
)

summary_df.to_csv(
    summary_path,
    index=False
)


# ============================================================
# 10. SAVE CANCELLATION LEAKAGE REPORT
# ============================================================

cancellation_summary_df = pd.DataFrame(
    cancellation_summaries
)

cancellation_report_path = (
    REPORT_DIR / "cancellation_leakage_report.csv"
)

cancellation_summary_df.to_csv(
    cancellation_report_path,
    index=False
)


# ============================================================
# 11. FINAL SUMMARY
# ============================================================

print("\n" + "=" * 60)
print("HISTORICAL CHURN DATASET SUMMARY")
print("=" * 60)

print(
    f"Total snapshot records: {len(churn_dataset):,}"
)

print(
    f"Unique customers across snapshots: "
    f"{churn_dataset['Customer ID'].nunique():,}"
)

print(
    f"Total churned snapshot records: "
    f"{churn_dataset['churn_90d'].sum():,}"
)

print(
    f"Total retained snapshot records: "
    f"{(churn_dataset['churn_90d'] == 0).sum():,}"
)

print("\nSnapshot-wise results:")

print(
    summary_df[
        [
            "cutoff_date",
            "customers",
            "churned_customers",
            "retained_customers",
            "churn_rate"
        ]
    ].to_string(index=False)
)

print("\nCancellation leakage summary:")

print(
    cancellation_summary_df.to_string(index=False)
)

print("\nFiles generated:")

print(parquet_path)

print(csv_path)

print(summary_path)

print(cancellation_report_path)

print("\nChurn dataset construction completed.")