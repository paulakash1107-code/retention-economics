import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = BASE_DIR / "data" / "raw" / "online_retail_II.xlsx"

# Load data
sheets = pd.read_excel(DATA_PATH, sheet_name=None)
df = pd.concat(sheets.values(), ignore_index=True)

df.columns = df.columns.str.strip()

df["Invoice"] = df["Invoice"].astype(str)
df["Revenue"] = df["Quantity"] * df["Price"]

# Separate price categories
negative_prices = df[df["Price"] < 0].copy()
zero_prices = df[df["Price"] == 0].copy()

print("\n========== NEGATIVE PRICE ANALYSIS ==========")

print("Negative price rows:", len(negative_prices))

print(negative_prices.to_string(index=False))

print("\n========== ZERO PRICE ANALYSIS ==========")

print("Zero price rows:", len(zero_prices))

print("Unique invoices:", zero_prices["Invoice"].nunique())

print("Unique customers:", zero_prices["Customer ID"].nunique())

print("\n========== ZERO PRICE DESCRIPTIONS ==========")

print(
    zero_prices["Description"]
    .value_counts(dropna=False)
    .head(25)
)

print("\n========== ZERO PRICE QUANTITY ==========")

print(zero_prices["Quantity"].describe())

print("\n========== ZERO PRICE SAMPLE RECORDS ==========")

print(
    zero_prices[
        [
            "Invoice",
            "StockCode",
            "Description",
            "Quantity",
            "Price",
            "Customer ID",
            "Country"
        ]
    ].head(30).to_string(index=False)
)

print("\n========== ZERO PRICE INVOICE TYPES ==========")

print(
    "C-prefixed zero-price rows:",
    zero_prices["Invoice"].str.startswith("C").sum()
)