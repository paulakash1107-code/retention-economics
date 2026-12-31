import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = (
    BASE_DIR
    / "data"
    / "processed"
    / "historical_churn_dataset.parquet"
)

df = pd.read_parquet(DATA_PATH)

print("\n========== DATASET OVERVIEW ==========")

print("Shape:", df.shape)

print("\nColumns:")
print(df.columns.tolist())

print("\nMissing values:")
print(df.isnull().sum())

print("\nStatistical summary:")
print(df.describe().round(2).to_string())

print("\n========== SNAPSHOT ANALYSIS ==========")

summary = df.groupby("cutoff_date").agg(
    Customers=("Customer ID", "count"),
    Average_Recency=("Recency", "mean"),
    Average_Spend=("Monetary", "mean"),
    Average_Frequency=("Frequency", "mean"),
    Churn_Rate=("churn_90d", "mean")
)

summary["Churn_Rate"] *= 100

print(summary.round(2).to_string())

print("\n========== SAMPLE CUSTOMERS ==========")

print(df.head(10).to_string(index=False))