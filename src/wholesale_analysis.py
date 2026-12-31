import pandas as pd
from pathlib import Path

# Locate dataset
BASE_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = BASE_DIR / "data" / "raw" / "online_retail_II.xlsx"

# Load both worksheets
sheets = pd.read_excel(DATA_PATH, sheet_name=None)
df = pd.concat(sheets.values(), ignore_index=True)

# Basic preparation
df.columns = df.columns.str.strip()
df["Invoice"] = df["Invoice"].astype(str)
df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])
df["Revenue"] = df["Quantity"] * df["Price"]

# Identify cancellation-related records
df["Is_C_Invoice"] = df["Invoice"].str.startswith("C")
df["Is_Negative_Quantity"] = df["Quantity"] < 0

# Keep positive sales for customer spending analysis
sales = df[
    (~df["Is_C_Invoice"]) &
    (df["Quantity"] > 0) &
    (df["Price"] >= 0) &
    (df["Customer ID"].notna())
].copy()

# Customer-level analysis
customer_summary = sales.groupby("Customer ID").agg(
    Total_Revenue=("Revenue", "sum"),
    Total_Quantity=("Quantity", "sum"),
    Invoice_Count=("Invoice", "nunique"),
    Transaction_Rows=("Invoice", "count"),
    First_Purchase=("InvoiceDate", "min"),
    Last_Purchase=("InvoiceDate", "max"),
    Countries=("Country", "nunique")
).reset_index()

customer_summary = customer_summary.sort_values(
    "Total_Revenue", ascending=False
)

print("\n========== TOP 20 CUSTOMERS ==========")
print(customer_summary.head(20).to_string(index=False))

print("\n========== REVENUE DISTRIBUTION ==========")
print(customer_summary["Total_Revenue"].describe(
    percentiles=[0.50, 0.75, 0.90, 0.95, 0.99, 0.995]
))

print("\n========== MULTI-COUNTRY CUSTOMERS ==========")
print(
    customer_summary[customer_summary["Countries"] > 1]
    .sort_values("Countries", ascending=False)
    .head(20)
    .to_string(index=False)
)

print("\n========== CANCELLATION SUMMARY ==========")
print("C-prefixed invoices:", df["Is_C_Invoice"].sum())
print("Negative quantity rows:", df["Is_Negative_Quantity"].sum())
print(
    "Both conditions:",
    (df["Is_C_Invoice"] & df["Is_Negative_Quantity"]).sum()
)

print("\n========== CUSTOMER REVENUE TOTALS ==========")
print("Customers analysed:", customer_summary["Customer ID"].nunique())
print("Positive sales revenue: £{:,.2f}".format(
    customer_summary["Total_Revenue"].sum()
))