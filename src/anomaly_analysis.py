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

# Find negative quantities without C-prefixed invoices
anomalies = df[
    (df["Quantity"] < 0) &
    (~df["Invoice"].str.startswith("C"))
].copy()

print("\n========== NEGATIVE QUANTITY WITHOUT C ==========")

print("Total rows:", len(anomalies))

print("Unique invoices:", anomalies["Invoice"].nunique())

print("Unique customers:", anomalies["Customer ID"].nunique())

print("\n========== QUANTITY DISTRIBUTION ==========")

print(anomalies["Quantity"].describe())

print("\n========== PRICE DISTRIBUTION ==========")

print(anomalies["Price"].describe())

print("\n========== REVENUE ==========")

print(
    "Total negative-quantity revenue: £{:,.2f}".format(
        anomalies["Revenue"].sum()
    )
)

print("\n========== TOP 15 NEGATIVE QUANTITY RECORDS ==========")

print(
    anomalies.sort_values("Quantity")[
        [
            "Invoice",
            "StockCode",
            "Description",
            "Quantity",
            "Price",
            "InvoiceDate",
            "Customer ID",
            "Country"
        ]
    ].head(15).to_string(index=False)
)

print("\n========== RECORDS BY COUNTRY ==========")

print(
    anomalies["Country"].value_counts().head(15)
)

print("\n========== DESCRIPTION FREQUENCY ==========")

print(
    anomalies["Description"]
    .value_counts(dropna=False)
    .head(20)
)