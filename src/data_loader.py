import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "data" / "raw" / "online_retail_II.xlsx"


def load_dataset():

    print("\n========== ANTBOX DATA LOADER ==========\n")

    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

    print("Loading dataset...")

    sheets = pd.read_excel(DATA_PATH, sheet_name=None)

    df = pd.concat(sheets.values(), ignore_index=True)

    print("\nDataset successfully loaded!")

    print("\n1. DATASET DIMENSIONS")
    print(f"Total rows: {df.shape[0]:,}")
    print(f"Total columns: {df.shape[1]}")

    print("\n2. COLUMN NAMES")
    print(df.columns.tolist())

    print("\n3. MISSING VALUES")
    print(df.isnull().sum())

    print("\n4. DUPLICATE RECORDS")
    print(f"Duplicates: {df.duplicated().sum():,}")

    print("\n5. PRELIMINARY REVENUE")

    df["Revenue"] = df["Quantity"] * df["Price"]

    print(f"Total recorded revenue: £{df['Revenue'].sum():,.2f}")

    print("\n6. FIRST FIVE RECORDS")
    print(df.head())

    print("\n========== INSPECTION COMPLETE ==========\n")

    return df


if __name__ == "__main__":
    dataset = load_dataset()