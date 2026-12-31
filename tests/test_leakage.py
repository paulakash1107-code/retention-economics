import pandas as pd
import pytest

from src.leakage_utils import validate_snapshot_dataset


def test_valid_snapshot_passes():
    data = pd.DataFrame({
        "Customer ID": [1001],
        "cutoff_date": ["2010-06-30"],
        "First_Purchase": ["2010-01-01"],
        "Last_Purchase": ["2010-06-28"],
        "churn_90d": [1],
        "Frequency": [5],
        "Monetary": [250.0],
        "Total_Quantity": [20],
        "Unique_Products": [8],
        "Recency": [2],
        "Orders_Last_30D": [2],
        "Orders_Last_90D": [3],
        "Orders_Last_365D": [5],
        "Spend_Last_30D": [100.0],
        "Spend_Last_90D": [150.0],
        "Spend_Last_365D": [250.0],
    })

    validate_snapshot_dataset(data)


def test_future_purchase_is_rejected():
    data = pd.DataFrame({
        "Customer ID": [1001],
        "cutoff_date": ["2010-06-30"],
        "First_Purchase": ["2010-01-01"],
        "Last_Purchase": ["2010-07-05"],
        "churn_90d": [1],
        "Frequency": [5],
        "Monetary": [250.0],
        "Total_Quantity": [20],
        "Unique_Products": [8],
        "Recency": [2],
        "Orders_Last_30D": [2],
        "Orders_Last_90D": [3],
        "Orders_Last_365D": [5],
        "Spend_Last_30D": [100.0],
        "Spend_Last_90D": [150.0],
        "Spend_Last_365D": [250.0],
    })

    with pytest.raises(AssertionError):
        validate_snapshot_dataset(data)
def test_late_cancelled_purchase_is_removed():

    purchase_keys = [
        "invoice",
        "customer",
        "stock",
        "quantity",
        "price",
        "date"
    ]

    history = pd.DataFrame({
        "invoice": [10001, 10002],
        "customer": [2001, 2002],
        "stock": ["A", "B"],
        "quantity": [2, 1],
        "price": [5.0, 8.0],
        "date": pd.to_datetime([
            "2010-06-10",
            "2010-06-20"
        ]),
        "revenue": [10.0, 8.0]
    })

    late_purchase_keys = pd.DataFrame({
        "invoice": [10001],
        "customer": [2001],
        "stock": ["A"],
        "quantity": [2],
        "price": [5.0],
        "date": pd.to_datetime([
            "2010-06-10"
        ])
    })

    from src.leakage_utils import exclude_late_cancelled_purchases

    filtered, excluded = exclude_late_cancelled_purchases(
        history,
        late_purchase_keys,
        purchase_keys
    )

    assert excluded == 1
    assert len(filtered) == 1
    assert filtered["invoice"].tolist() == [10002]