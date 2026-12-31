import pandas as pd
import numpy as np
from pathlib import Path

# ==========================================
# 1. PATH CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "data" / "raw" / "online_retail_II.xlsx"
PROCESSED_DIR = BASE_DIR / "data" / "processed"
REPORT_DIR = BASE_DIR / "reports"

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

# ==========================================
# 2. LOAD DATA
# ==========================================

print("\nLoading dataset...")

sheets = pd.read_excel(DATA_PATH, sheet_name=None)
df = pd.concat(sheets.values(), ignore_index=True)

original_rows = len(df)

# Convert columns into appropriate data types
df["Invoice"] = df["Invoice"].astype("string").str.strip()
df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"], errors="coerce")
df["Quantity"] = pd.to_numeric(df["Quantity"], errors="coerce")
df["Price"] = pd.to_numeric(df["Price"], errors="coerce")
df["Customer ID"] = pd.to_numeric(df["Customer ID"], errors="coerce")

# Calculate revenue before deduplication
df["Revenue"] = df["Quantity"] * df["Price"]
original_revenue = df["Revenue"].sum()

# ==========================================
# 3. REMOVE EXACT DUPLICATES
# ==========================================

duplicate_count = df.duplicated().sum()

df = df.drop_duplicates().copy()

deduplicated_rows = len(df)
deduplicated_revenue = df["Revenue"].sum()

# ==========================================
# 4. IDENTIFY EXCLUSION REASONS
# ==========================================

df["Exclusion_Reason"] = ""

conditions = [
    (df["Invoice"].str.startswith("C", na=False), "Cancelled invoice"),
    (df["Quantity"] < 0, "Negative quantity"),
    (df["Price"] < 0, "Negative price"),
    (df["Customer ID"].isna(), "Missing Customer ID"),
    (df["InvoiceDate"].isna(), "Invalid invoice date"),
    (df["Quantity"].isna(), "Missing/invalid quantity"),
    (df["Price"].isna(), "Missing/invalid price"),
    (df["Quantity"] == 0, "Zero quantity")
]

for condition, reason in conditions:
    mask = (df["Exclusion_Reason"] == "") & condition
    df.loc[mask, "Exclusion_Reason"] = reason

# ==========================================
# 5. SEPARATE CLEAN TRANSACTIONS
# ==========================================

clean_df = df[df["Exclusion_Reason"] == ""].copy()

excluded_df = df[df["Exclusion_Reason"] != ""].copy()

clean_rows = len(clean_df)
excluded_rows = len(excluded_df)

clean_revenue = clean_df["Revenue"].sum()
excluded_revenue = excluded_df["Revenue"].sum()

# ==========================================
# 6. RECONCILIATION CHECK
# ==========================================

revenue_difference = deduplicated_revenue - (
    clean_revenue + excluded_revenue
)

print("\n========== RECONCILIATION ==========")

print(f"Original rows: {original_rows}")
print(f"Duplicate rows removed: {duplicate_count}")
print(f"Rows after deduplication: {deduplicated_rows}")
print(f"Clean transaction rows: {clean_rows}")
print(f"Excluded rows: {excluded_rows}")

print(f"\nOriginal recorded revenue: £{original_revenue:,.2f}")
print(f"Deduplicated recorded revenue: £{deduplicated_revenue:,.2f}")
print(f"Clean revenue: £{clean_revenue:,.2f}")
print(f"Excluded revenue: £{excluded_revenue:,.2f}")
print(f"Reconciliation difference: £{revenue_difference:,.8f}")

assert clean_rows + excluded_rows == deduplicated_rows
assert abs(revenue_difference) < 0.01

print("\nRevenue reconciliation successful!")

# ==========================================
# 7. EXCLUSION REPORT
# ==========================================

reason_report = (
    excluded_df.groupby("Exclusion_Reason")
    .agg(
        Rows_Removed=("Invoice", "size"),
        Revenue_Impact=("Revenue", "sum")
    )
    .reset_index()
)

# ==========================================
# 8. CUSTOMER-LEVEL TABLE
# ==========================================

clean_df["Customer ID"] = clean_df["Customer ID"].astype(int)

invoice_values = (
    clean_df.groupby(["Customer ID", "Invoice"])["Revenue"]
    .sum()
    .reset_index()
)

invoice_aov = (
    invoice_values.groupby("Customer ID")["Revenue"]
    .mean()
    .rename("Average_Order_Value")
)

customer_table = (
    clean_df.groupby("Customer ID")
    .agg(
        Total_Spend=("Revenue", "sum"),
        Total_Orders=("Invoice", "nunique"),
        Total_Quantity=("Quantity", "sum"),
        First_Purchase=("InvoiceDate", "min"),
        Last_Purchase=("InvoiceDate", "max"),
        Countries_Count=("Country", "nunique")
    )
    .reset_index()
)

customer_table = customer_table.merge(
    invoice_aov,
    on="Customer ID",
    how="left"
)

reference_date = clean_df["InvoiceDate"].max() + pd.Timedelta(days=1)

customer_table["Recency"] = (
    reference_date - customer_table["Last_Purchase"]
).dt.days

# ==========================================
# 9. SAVE OUTPUTS
# ==========================================

clean_df["StockCode"] = clean_df["StockCode"].astype(str)
clean_df["Description"] = clean_df["Description"].astype("string")
clean_df["Country"] = clean_df["Country"].astype("string")

clean_df.to_parquet(
    PROCESSED_DIR / "clean_transactions.parquet",
    index=False
)

customer_table.to_csv(
    PROCESSED_DIR / "customer_table.csv",
    index=False
)

reason_report.to_csv(
    REPORT_DIR / "exclusion_reason_report.csv",
    index=False
)

quality_report = pd.DataFrame({
    "Metric": [
        "Original_Rows",
        "Exact_Duplicates_Removed",
        "Rows_After_Deduplication",
        "Clean_Transaction_Rows",
        "Excluded_Rows",
        "Original_Recorded_Revenue",
        "Deduplicated_Recorded_Revenue",
        "Clean_Revenue",
        "Excluded_Revenue",
        "Revenue_Reconciliation_Difference",
        "Unique_Customers"
    ],
    "Value": [
        original_rows,
        duplicate_count,
        deduplicated_rows,
        clean_rows,
        excluded_rows,
        original_revenue,
        deduplicated_revenue,
        clean_revenue,
        excluded_revenue,
        revenue_difference,
        len(customer_table)
    ]
})

quality_report.to_csv(
    REPORT_DIR / "data_quality_report.csv",
    index=False
)

# ==========================================
# 10. FINAL SUMMARY
# ==========================================

print("\n========== EXCLUSION BREAKDOWN ==========")
print(reason_report.to_string(index=False))

print("\n========== CUSTOMER TABLE ==========")
print(f"Unique customers: {len(customer_table)}")
print(customer_table.head())

print("\nAll cleaning outputs saved successfully!")