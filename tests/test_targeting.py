
import pandas as pd
import numpy as np


RETENTION_COST = 10.0
SAVE_RATE = 0.25
GROSS_MARGIN = 0.30


def calculate_expected_value(
    probability,
    spend,
    cost=RETENTION_COST,
    save_rate=SAVE_RATE,
    margin=GROSS_MARGIN
):
    return (
        probability * save_rate * margin * spend
        - cost
    )


def test_expected_value_calculation():

    result = calculate_expected_value(
        probability=0.8,
        spend=1000
    )

    expected = 0.8 * 0.25 * 0.30 * 1000 - 10

    assert np.isclose(result, expected)


def test_policy_c_selects_only_positive_value():

    df = pd.DataFrame({
        "Expected_Net_Value": [
            50,
            30,
            10,
            -5,
            -20
        ]
    })

    budget = 3

    selected = df[
        df["Expected_Net_Value"] > 0
    ].sort_values(
        "Expected_Net_Value",
        ascending=False
    ).head(budget)

    assert len(selected) == 3

    assert (
        selected["Expected_Net_Value"] > 0
    ).all()


def test_targeting_respects_budget():

    df = pd.DataFrame({
        "Recency": [100, 90, 80, 70, 60],
        "Model_Probability": [
            0.9, 0.8, 0.7, 0.6, 0.5
        ],
        "Expected_Net_Value": [
            50, 40, 30, 20, 10
        ]
    })

    budget = 2

    policy_a = df.sort_values(
        "Recency",
        ascending=False
    ).head(budget)

    policy_b = df.sort_values(
        "Model_Probability",
        ascending=False
    ).head(budget)

    policy_c = df[
        df["Expected_Net_Value"] > 0
    ].sort_values(
        "Expected_Net_Value",
        ascending=False
    ).head(budget)

    assert len(policy_a) <= budget
    assert len(policy_b) <= budget
    assert len(policy_c) <= budget