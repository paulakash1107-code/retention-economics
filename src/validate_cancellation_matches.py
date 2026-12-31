
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent

INPUT_PATH = ROOT / "reports" / "cancellation_matching_details.csv"
OUTPUT_PATH = ROOT / "reports" / "cancellation_match_validation.csv"

df = pd.read_csv(INPUT_PATH)

df["Cancellation_Date"] = pd.to_datetime(df["Cancellation_Date"])
df["Candidate_Purchase_Date"] = pd.to_datetime(
    df["Candidate_Purchase_Date"]
)

unique = df[df["Match_Status"] == "UNIQUE_MATCH"].copy()

# Identify reuse at the individual product-line level.
line_keys = [
    "Candidate_Purchase_Invoice",
    "Customer_ID",
    "StockCode",
    "Quantity_Cancelled",
    "Price"
]

line_reuse = (
    unique.groupby(line_keys, dropna=False)
    .size()
    .reset_index(name="Cancellation_Count")
)

reused_lines = line_reuse[
    line_reuse["Cancellation_Count"] > 1
]

# Calculate cancellation delay.
unique["Days_Between"] = (
    unique["Cancellation_Date"]
    - unique["Candidate_Purchase_Date"]
).dt.total_seconds() / 86400

print("\n========== PURCHASE-LINE VALIDATION ==========")
print("Unique candidate records:", len(unique))
print("Distinct candidate purchase lines:", len(line_reuse))
print("Repeated candidate purchase lines:", len(reused_lines))

print("\n========== CANCELLATION DELAY ==========")
print(unique["Days_Between"].describe().round(2))

print("\n========== MATCH STATUS ==========")
print(unique["Match_Status"].value_counts())

print("\n========== REPEATED PURCHASE-LINE EXAMPLES ==========")
if len(reused_lines):
    print(reused_lines.head(10).to_string(index=False))
else:
    print("No repeated candidate purchase lines found.")

unique.to_csv(OUTPUT_PATH, index=False)

print("\nValidation report saved:")
print(OUTPUT_PATH)
