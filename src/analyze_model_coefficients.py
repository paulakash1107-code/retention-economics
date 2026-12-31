import joblib
import pandas as pd
import numpy as np
from pathlib import Path

MODEL_PATH = Path("models/logistic_regression_churn.joblib")
OUTPUT_PATH = Path("reports/logistic_regression_coefficients.csv")

FEATURES = [
    "Frequency",
    "Monetary",
    "Total_Quantity",
    "Unique_Products",
    "Recency",
    "Average_Order_Value",
    "Customer_Age_Days",
    "Orders_Last_30D",
    "Spend_Last_30D",
    "Orders_Last_90D",
    "Spend_Last_90D"
]

model = joblib.load(MODEL_PATH)

classifier = model.named_steps["classifier"]
coefficients = classifier.coef_[0]

results = pd.DataFrame({
    "Feature": FEATURES,
    "Coefficient": coefficients,
    "Odds_Ratio_per_1SD": np.exp(coefficients)
})

results["Absolute_Coefficient"] = results["Coefficient"].abs()

results = results.sort_values(
    "Absolute_Coefficient",
    ascending=False
)

OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
results.to_csv(OUTPUT_PATH, index=False)

print("\n========== MODEL COEFFICIENT ANALYSIS ==========")
print(results.to_string(index=False))

print(f"\nSaved to: {OUTPUT_PATH}")