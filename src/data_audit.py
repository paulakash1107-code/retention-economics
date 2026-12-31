import pandas as pd
from pathlib import Path

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "raw" / "online_retail_II.xlsx"


def audit_dataset():

    print("\n========== ANTBOX DATA QUALITY AUDIT ==========\n")

    sheets = pd.read_excel(DATA_PATH, sheet_name=None)

    df = pd.concat(sheets.values(), ignore_index=True)

    df.columns = df.columns.str.strip()

    df["Invoice"] = df["Invoice"].astype(str)

    df["Revenue"] = df["Quantity"] * df["Price"]

    print("\n1. CANCELLATION ANALYSIS")

    cancelled_invoice = df["Invoice"].str.startswith("C")

    negative_quantity = df["Quantity"] < 0

    print(f"C-prefixed invoices: {cancelled_invoice.sum():,}")
    print(f"Negative quantities: {negative_quantity.sum():,}")

    print(
        "Both conditions:",
        (cancelled_invoice & negative_quantity).sum()
    )

    print(
        "Union of cancellation indicators:",
        (cancelled_invoice | negative_quantity).sum()
    )

    # 2. Price analysis
    print("\n2. PRICE ANALYSIS")

    print("Negative prices:", (df["Price"] < 0).sum())
    print("Zero prices:", (df["Price"] == 0).sum())

    print("\nPrice distribution:")
    print(df["Price"].describe())

    # 3. Quantity analysis
    print("\n3. QUANTITY ANALYSIS")

    print(df["Quantity"].describe())

    # 4. Customer analysis
    print("\n4. CUSTOMER ANALYSIS")

    print("Unique Customer IDs:",
          df["Customer ID"].nunique())

    print("\nTop 10 customers by recorded revenue:")

    customer_spend = (
        df.dropna(subset=["Customer ID"])
        .groupby("Customer ID")["Revenue"]
        .sum()
        .sort_values(ascending=False)
    )

    print(customer_spend.head(10))

    print("\n5. COUNTRY ANALYSIS")

    print("Number of countries:", df["Country"].nunique())

    print("\nTop 10 countries by transactions:")

    print(df["Country"].value_counts().head(10))

    print("\n6. DATE ANALYSIS")

    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])

    print("First transaction:", df["InvoiceDate"].min())
    print("Last transaction:", df["InvoiceDate"].max())

    df["Month"] = df["InvoiceDate"].dt.month

    print("\nMonthly transaction counts:")

    print(df["Month"].value_counts().sort_index())

    # 7. Q4 analysis
    print("\n7. Q4 SEASONALITY")

    df["Quarter"] = df["InvoiceDate"].dt.quarter

    quarterly_revenue = df.groupby("Quarter")["Revenue"].sum()

    print(quarterly_revenue)

    print("\n========== AUDIT COMPLETE ==========\n")


if __name__ == "__main__":
    audit_dataset()