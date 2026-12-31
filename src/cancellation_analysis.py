import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = BASE_DIR / "data" / "raw" / "online_retail_II.xlsx"

# Load dataset
sheets = pd.read_excel(DATA_PATH, sheet_name=None)
df = pd.concat(sheets.values(), ignore_index=True)

df.columns = df.columns.str.strip()

df["Invoice"] = df["Invoice"].astype(str)
df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])

df["Revenue"] = df["Quantity"] * df["Price"]

# Identify cancellation records
df["Is_C_Invoice"] = df["Invoice"].str.startswith("C")
df["Is_Negative_Quantity"] = df["Quantity"] < 0

# Separate normal invoices and cancellation invoices
normal = df[~df["Is_C_Invoice"]].copy()
cancelled = df[df["Is_C_Invoice"]].copy()

# Remove C prefix to investigate possible original invoice references
cancelled["Original_Invoice"] = cancelled["Invoice"].str[1:]

# Check whether corresponding invoice numbers exist
normal_invoice_ids = set(normal["Invoice"].unique())

cancelled["Matching_Invoice_Exists"] = (
    cancelled["Original_Invoice"].isin(normal_invoice_ids)
)

print("\n========== CANCELLATION INVESTIGATION ==========")

print("Cancellation rows:", len(cancelled))

print(
    "Cancellation invoice numbers:",
    cancelled["Invoice"].nunique()
)

print(
    "Cancellation rows with matching invoice number:",
    cancelled["Matching_Invoice_Exists"].sum()
)

print(
    "Cancellation rows without matching invoice number:",
    (~cancelled["Matching_Invoice_Exists"]).sum()
)

print("\n========== CANCELLATION QUANTITIES ==========")

print(cancelled["Quantity"].describe())

print("\n========== CANCELLATION REVENUE ==========")

print(
    "Total cancellation revenue: £{:,.2f}".format(
        cancelled["Revenue"].sum()
    )
)

print("\n========== CANCELLATIONS BY YEAR ==========")

print(
    cancelled.groupby(
        cancelled["InvoiceDate"].dt.year
    ).agg(
        Rows=("Invoice", "count"),
        Invoices=("Invoice", "nunique"),
        Revenue=("Revenue", "sum")
    )
)

print("\n========== SAMPLE CANCELLATION RECORDS ==========")

print(
    cancelled[
        [
            "Invoice",
            "Original_Invoice",
            "StockCode",
            "Quantity",
            "Price",
            "InvoiceDate",
            "Customer ID",
            "Matching_Invoice_Exists"
        ]
    ].head(20).to_string(index=False)
)