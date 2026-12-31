from pathlib import Path
from collections import defaultdict

import pandas as pd
import numpy as np


# ============================================================
# 1. CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = (
    PROJECT_ROOT / "data" / "raw" / "online_retail_II.xlsx"
)

REPORT_DIR = PROJECT_ROOT / "reports"
REPORT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 2. LOAD ORIGINAL DATA
# ============================================================

print("\nLoading original Excel dataset...")

sheets = pd.read_excel(
    DATA_PATH,
    sheet_name=None
)

df = pd.concat(
    sheets.values(),
    ignore_index=True
)

print(f"Original rows: {len(df):,}")


# ============================================================
# 3. BASIC PREPROCESSING
# ============================================================

df["InvoiceDate"] = pd.to_datetime(
    df["InvoiceDate"],
    errors="coerce"
)

df["Quantity"] = pd.to_numeric(
    df["Quantity"],
    errors="coerce"
)

df["Price"] = pd.to_numeric(
    df["Price"],
    errors="coerce"
)

df["Customer ID"] = pd.to_numeric(
    df["Customer ID"],
    errors="coerce"
)

df["Invoice"] = df["Invoice"].astype(str).str.strip()

df["StockCode"] = (
    df["StockCode"].astype(str).str.strip()
)

# Round prices to two decimal places for matching
df["Price_Key"] = df["Price"].round(2)


# ============================================================
# 4. IDENTIFY CANCELLATIONS AND PURCHASES
# ============================================================

# C-prefixed invoice records
cancellation_mask = (
    df["Invoice"].str.upper().str.startswith("C")
)

cancellations = df[cancellation_mask].copy()

# Positive purchase records
purchases = df[
    (~cancellation_mask) &
    (df["Quantity"] > 0) &
    (df["Price"] >= 0) &
    (df["Customer ID"].notna()) &
    (df["InvoiceDate"].notna())
].copy()

print("\n========== TRANSACTION COUNTS ==========")

print(f"C-prefixed cancellation rows: {len(cancellations):,}")

print(f"Positive purchase rows: {len(purchases):,}")

print(
    "Cancellations with Customer ID:",
    cancellations["Customer ID"].notna().sum()
)


# ============================================================
# 5. PREPARE CANCELLATION MATCHING KEYS
# ============================================================

# Only cancellation rows with usable customer/product details
valid_cancellations = cancellations[
    (cancellations["Customer ID"].notna()) &
    (cancellations["InvoiceDate"].notna()) &
    (cancellations["Quantity"] < 0) &
    (cancellations["Price"] >= 0)
].copy()

valid_cancellations["Customer ID"] = (
    valid_cancellations["Customer ID"].astype(int)
)

valid_cancellations["Abs_Quantity"] = (
    valid_cancellations["Quantity"].abs()
)

purchases["Customer ID"] = (
    purchases["Customer ID"].astype(int)
)

purchases["Abs_Quantity"] = purchases["Quantity"].abs()


MATCH_KEYS = [
    "Customer ID",
    "StockCode",
    "Abs_Quantity",
    "Price_Key"
]


# ============================================================
# 6. BUILD PURCHASE LOOKUP
# ============================================================

print("\nBuilding purchase lookup...")

purchase_lookup = defaultdict(list)

for row in purchases[
    MATCH_KEYS + ["InvoiceDate", "Invoice"]
].itertuples(index=False, name=None):

    customer_id, stock_code, quantity, price, date, invoice = row

    key = (
        customer_id,
        stock_code,
        quantity,
        price
    )

    purchase_lookup[key].append(
        (date, invoice)
    )


# Sort purchase dates for each matching key
for key in purchase_lookup:

    purchase_lookup[key].sort(
        key=lambda x: x[0]
    )


# ============================================================
# 7. MATCH CANCELLATIONS TO EARLIER PURCHASES
# ============================================================

print("\nMatching cancellation records...")

results = []

for row in valid_cancellations[
    MATCH_KEYS + ["InvoiceDate", "Invoice"]
].itertuples(index=False, name=None):

    customer_id, stock_code, quantity, price, cancel_date, cancel_invoice = row

    key = (
        customer_id,
        stock_code,
        quantity,
        price
    )

    candidates = purchase_lookup.get(key, [])

    # Only consider purchases before cancellation date
    earlier_purchases = [
        (purchase_date, purchase_invoice)
        for purchase_date, purchase_invoice in candidates
        if purchase_date < cancel_date
    ]

    if len(earlier_purchases) == 0:

        status = "UNMATCHED"

        purchase_date = pd.NaT
        purchase_invoice = None

    elif len(earlier_purchases) == 1:

        status = "UNIQUE_MATCH"

        purchase_date, purchase_invoice = (
            earlier_purchases[0]
        )

    else:

        status = "AMBIGUOUS_MATCH"

        # Nearest earlier purchase is recorded for inspection.
        # This is NOT treated as a proven match.
        purchase_date, purchase_invoice = (
            earlier_purchases[-1]
        )

    results.append({

        "Cancellation_Invoice": cancel_invoice,

        "Customer_ID": customer_id,

        "StockCode": stock_code,

        "Quantity_Cancelled": quantity,

        "Price": price,

        "Cancellation_Date": cancel_date,

        "Match_Status": status,

        "Candidate_Count": len(earlier_purchases),

        "Candidate_Purchase_Date": purchase_date,

        "Candidate_Purchase_Invoice": purchase_invoice

    })


# ============================================================
# 8. CREATE MATCHING REPORT
# ============================================================

matching_df = pd.DataFrame(results)

print("\n========== MATCHING RESULTS ==========")

if len(matching_df) > 0:

    status_counts = (
        matching_df["Match_Status"]
        .value_counts()
    )

    print(status_counts.to_string())

    print("\nMatching percentages:")

    print(
        (
            status_counts / len(matching_df) * 100
        ).round(2).to_string()
    )

    print("\nTotal valid cancellation rows:", len(matching_df))

else:

    print("No valid cancellation records available for matching.")


# ============================================================
# 9. SAVE DETAILED MATCHING RESULTS
# ============================================================

matching_path = (
    REPORT_DIR / "cancellation_matching_details.csv"
)

matching_df.to_csv(
    matching_path,
    index=False
)


# ============================================================
# 10. SAVE SUMMARY
# ============================================================

summary = pd.DataFrame({

    "Metric": [

        "Original dataset rows",

        "C-prefixed cancellation rows",

        "Valid cancellation rows",

        "Unique matches",

        "Ambiguous matches",

        "Unmatched cancellations"

    ],

    "Count": [

        len(df),

        len(cancellations),

        len(valid_cancellations),

        (
            (matching_df["Match_Status"] == "UNIQUE_MATCH").sum()
            if len(matching_df) else 0
        ),

        (
            (matching_df["Match_Status"] == "AMBIGUOUS_MATCH").sum()
            if len(matching_df) else 0
        ),

        (
            (matching_df["Match_Status"] == "UNMATCHED").sum()
            if len(matching_df) else 0
        )

    ]

})

summary_path = (
    REPORT_DIR / "cancellation_matching_summary.csv"
)

summary.to_csv(
    summary_path,
    index=False
)


# ============================================================
# 11. FINAL OUTPUT
# ============================================================

print("\n========== FINAL AUDIT SUMMARY ==========")

print(summary.to_string(index=False))

print("\nReports saved:")

print(matching_path)

print(summary_path)

print("\nCancellation matching audit completed.")