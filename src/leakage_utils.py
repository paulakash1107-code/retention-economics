import pandas as pd


def exclude_late_cancelled_purchases(
    history: pd.DataFrame,
    late_purchase_keys: pd.DataFrame,
    purchase_keys: list[str],
) -> tuple[pd.DataFrame, int]:
    """
    Remove historical purchase lines that were uniquely matched
    to cancellations occurring after the observation cutoff.
    """

    if late_purchase_keys.empty:
        return history.copy(), 0

    flagged_keys = (
        late_purchase_keys[purchase_keys]
        .drop_duplicates()
        .assign(_Potentially_Cancelled=True)
    )

    checked = history.merge(
        flagged_keys,
        on=purchase_keys,
        how="left",
        validate="many_to_one"
    )

    is_flagged = checked["_Potentially_Cancelled"].notna()

    excluded_count = int(is_flagged.sum())

    filtered = (
        checked.loc[~is_flagged]
        .drop(columns=["_Potentially_Cancelled"])
        .copy()
    )

    # Confirm that no flagged purchase remains.
    remaining = filtered.merge(
        flagged_keys[purchase_keys],
        on=purchase_keys,
        how="inner"
    )

    assert remaining.empty, (
        "Potentially cancelled purchase remains in historical features!"
    )

    return filtered, excluded_count


def validate_snapshot_dataset(df: pd.DataFrame) -> None:

    required_columns = [
        "Customer ID",
        "cutoff_date",
        "First_Purchase",
        "Last_Purchase",
        "churn_90d",
        "Frequency",
        "Monetary",
        "Recency",
        "Total_Quantity",
        "Unique_Products",
        "Orders_Last_30D",
        "Orders_Last_90D",
        "Orders_Last_365D",
        "Spend_Last_30D",
        "Spend_Last_90D",
        "Spend_Last_365D",
    ]

    missing = set(required_columns) - set(df.columns)

    assert not missing, f"Missing required columns: {missing}"

    data = df.copy()

    data["cutoff_date"] = pd.to_datetime(data["cutoff_date"])
    data["First_Purchase"] = pd.to_datetime(data["First_Purchase"])
    data["Last_Purchase"] = pd.to_datetime(data["Last_Purchase"])

    assert (
        data["Last_Purchase"].dt.normalize()
        <= data["cutoff_date"].dt.normalize()
    ).all(), "Historical purchase found after cutoff!"

    assert (
        data["First_Purchase"] <= data["Last_Purchase"]
    ).all(), "First purchase occurs after last purchase!"

    assert set(data["churn_90d"].unique()).issubset({0, 1}), (
        "Invalid churn labels found!"
    )

    assert not data.duplicated(
        subset=["Customer ID", "cutoff_date"]
    ).any(), "Duplicate customer-cutoff records found!"

    numerical_columns = [
        "Frequency",
        "Monetary",
        "Total_Quantity",
        "Unique_Products",
        "Recency",
        "Orders_Last_30D",
        "Orders_Last_90D",
        "Orders_Last_365D",
        "Spend_Last_30D",
        "Spend_Last_90D",
        "Spend_Last_365D",
    ]

    for column in numerical_columns:
        assert (data[column] >= 0).all(), (
            f"Negative values found in {column}"
        )

    assert len(data) > 0, "Snapshot dataset is empty!"

    print("All snapshot leakage and structural checks passed.")