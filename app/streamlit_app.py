import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from pathlib import Path


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Retention Economics",
    page_icon=None,
    layout="wide",
    initial_sidebar_state="expanded"
)


# ============================================================
# PATHS AND CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent

PREDICTION_PATH = (
    BASE_DIR
    / "data"
    / "processed"
    / "churn_model_test_predictions.parquet"
)

GBP_USD_RATES = {
    "2010-12-31": 1.5655,
    "2011-03-31": 1.6030,
    "2011-06-30": 1.6056
}


# ============================================================
# VISUAL STYLE
# ============================================================

st.markdown(
    """
    <style>

    .stApp {
        background-color: #0d1420;
        color: #e5e7eb;
    }

    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 3rem;
        max-width: 1500px;
    }

    header[data-testid="stHeader"] {
        background: transparent;
    }

    [data-testid="stDecoration"] {
        display: none;
    }

    [data-testid="stSidebar"] {
        background-color: #111a28;
        border-right: 1px solid #253246;
    }

    [data-testid="stSidebar"] p {
        color: #aab6c6;
    }

    [data-testid="stSidebar"] h1,
    [data-testid="stSidebar"] h2,
    [data-testid="stSidebar"] h3 {
        color: #f1f5f9;
    }

    h1, h2, h3, h4 {
        color: #f1f5f9 !important;
        letter-spacing: -0.4px;
    }

    p, li, label {
        color: #c5ceda;
    }

    .product-header {
        padding: 18px 0 25px 0;
        border-bottom: 1px solid #29364a;
        margin-bottom: 28px;
    }

    .product-kicker {
        color: #91a4bb;
        font-size: 11px;
        font-weight: 600;
        letter-spacing: 2.2px;
        text-transform: uppercase;
        margin-bottom: 12px;
    }

    .product-title {
        color: #f4f6fa;
        font-size: 38px;
        font-weight: 650;
        letter-spacing: -1.5px;
        line-height: 1.2;
        margin: 0;
    }

    .product-meta {
        color: #8493a7;
        font-size: 13px;
        margin-top: 12px;
        letter-spacing: 0.2px;
    }

    .section-label {
        color: #91a4bb;
        font-size: 11px;
        font-weight: 650;
        letter-spacing: 1.8px;
        text-transform: uppercase;
        margin-top: 28px;
        margin-bottom: 14px;
    }

    [data-testid="stMetric"] {
        background-color: #151f2e;
        border: 1px solid #29374b;
        border-radius: 7px;
        padding: 17px 18px;
    }

    [data-testid="stMetricLabel"] {
        color: #98a8bb;
        font-size: 12px;
    }

    [data-testid="stMetricValue"] {
        color: #f1f5f9;
        font-size: 25px;
        font-weight: 600;
    }

    [data-testid="stPlotlyChart"] {
        background-color: #111a28;
        border: 1px solid #29374b;
        border-radius: 7px;
        padding: 8px;
    }

    [data-testid="stDataFrame"] {
        border: 1px solid #29374b;
        border-radius: 7px;
        overflow: hidden;
    }

    div[data-baseweb="select"] > div {
        background-color: #151f2e;
        border-color: #35445a;
    }

    div[data-testid="stSlider"] {
        padding-bottom: 10px;
    }

    hr {
        border-color: #29364a;
        margin-top: 25px;
        margin-bottom: 25px;
    }

    .decision-panel {
        background-color: #151f2e;
        border: 1px solid #34445a;
        border-left: 3px solid #8ba6c4;
        border-radius: 5px;
        padding: 17px 18px;
        margin-top: 8px;
    }

    .decision-title {
        color: #e8edf4;
        font-size: 15px;
        font-weight: 600;
        margin-bottom: 8px;
    }

    .decision-text {
        color: #aab8c9;
        font-size: 13px;
        line-height: 1.7;
    }

    .method-text {
        color: #aebaca;
        font-size: 13px;
        line-height: 1.8;
    }

    .footer-text {
        color: #718096;
        font-size: 11px;
        padding-top: 10px;
        letter-spacing: 0.5px;
    }

    </style>
    """,
    unsafe_allow_html=True
)


# ============================================================
# LOAD AND VALIDATE DATA
# ============================================================

@st.cache_data
def load_data():

    if not PREDICTION_PATH.exists():
        raise FileNotFoundError(
            f"Prediction file not found: {PREDICTION_PATH}"
        )

    data = pd.read_parquet(PREDICTION_PATH)

    required = [
        "Customer ID",
        "cutoff_date",
        "churn_90d",
        "Recency",
        "Spend_Last_90D",
        "Model_Probability"
    ]

    missing = [
        col for col in required
        if col not in data.columns
    ]

    if missing:
        raise ValueError(
            f"Missing columns: {missing}"
        )

    if data[required].isnull().any().any():
        raise ValueError(
            "Missing values in prediction dataset."
        )

    if not data["churn_90d"].isin([0, 1]).all():
        raise ValueError(
            "Invalid churn labels."
        )

    if not data["Model_Probability"].between(0, 1).all():
        raise ValueError(
            "Invalid model probabilities."
        )

    if (data["Spend_Last_90D"] < 0).any():
        raise ValueError(
            "Negative customer spending detected."
        )

    if data.duplicated(
        ["Customer ID", "cutoff_date"]
    ).any():
        raise ValueError(
            "Duplicate customer-cutoff records."
        )

    data["cutoff_date"] = pd.to_datetime(
        data["cutoff_date"]
    )

    return data


try:

    df = load_data()

except Exception as error:

    st.error(
        f"Unable to load prediction data: {error}"
    )

    st.stop()


# ============================================================
# APPLICATION HEADER
# Use st.html() instead of st.markdown() for raw HTML.
# ============================================================

st.html(
    """
    <div class="product-header">

        <div class="product-kicker">
            CUSTOMER ANALYTICS / RETENTION STRATEGY
        </div>

        <h1 class="product-title">
            Retention Economics
        </h1>

        <div class="product-meta">
            Customer risk assessment &nbsp;·&nbsp;
            Campaign economics &nbsp;·&nbsp;
            Budget allocation
        </div>

    </div>
    """
)


# ============================================================
# SIDEBAR — CAMPAIGN ASSUMPTIONS
# ============================================================

st.sidebar.markdown(
    "## Campaign assumptions"
)

st.sidebar.caption(
    "Adjust the inputs to see how the targeting strategy changes."
)

budget_percentage = st.sidebar.slider(
    "Targeting budget",
    min_value=1,
    max_value=50,
    value=10,
    step=1,
    format="%d%%"
) / 100

retention_cost_usd = st.sidebar.slider(
    "Offer cost (USD)",
    min_value=1.0,
    max_value=100.0,
    value=15.0,
    step=1.0,
    format="$%.0f"
)

gross_margin = st.sidebar.slider(
    "Gross margin",
    min_value=1,
    max_value=100,
    value=30,
    step=1,
    format="%d%%"
) / 100

save_rate = st.sidebar.slider(
    "Assumed save rate",
    min_value=1,
    max_value=100,
    value=25,
    step=1,
    format="%d%%"
) / 100

st.sidebar.divider()

available_cutoffs = sorted(
    df["cutoff_date"].dt.strftime("%Y-%m-%d").unique()
)

selected_cutoff = st.sidebar.selectbox(
    "Evaluation window",
    ["All Test Windows"] + available_cutoffs
)

st.sidebar.divider()

st.sidebar.caption(
    "Campaign assumptions change the financial estimates. "
    "The trained model predictions remain fixed."
)


# ============================================================
# FILTER DATA
# ============================================================

if selected_cutoff == "All Test Windows":

    working_df = df.copy()

else:

    working_df = df[
        df["cutoff_date"].dt.strftime("%Y-%m-%d")
        == selected_cutoff
    ].copy()


# ============================================================
# FINANCIAL AND POLICY CALCULATIONS
# ============================================================

def calculate_policy_results(
    data,
    budget_pct,
    offer_cost_usd,
    margin,
    save_probability
):

    results = []
    selections = []

    for cutoff, period in data.groupby(
        "cutoff_date",
        sort=True
    ):

        period = period.copy()

        cutoff_string = cutoff.strftime("%Y-%m-%d")

        exchange_rate = GBP_USD_RATES.get(
            cutoff_string
        )

        if exchange_rate is None:
            raise ValueError(
                f"Missing GBP/USD rate for {cutoff_string}"
            )

        offer_cost_gbp = (
            offer_cost_usd / exchange_rate
        )

        customer_count = len(period)

        budget_count = int(
            np.floor(customer_count * budget_pct)
        )

        period["Expected_Net_Value"] = (
            period["Model_Probability"]
            * save_probability
            * margin
            * period["Spend_Last_90D"]
            - offer_cost_gbp
        )

        policies = {

            "A — Recency": period.sort_values(
                "Recency",
                ascending=False
            ),

            "B — Churn Probability": period.sort_values(
                "Model_Probability",
                ascending=False
            ),

            "C — Expected Value": period[
                period["Expected_Net_Value"] > 0
            ].sort_values(
                "Expected_Net_Value",
                ascending=False
            )

        }

        for policy_name, ranked in policies.items():

            selected = ranked.head(
                budget_count
            ).copy()

            targeted = len(selected)

            total_cost = (
                targeted * offer_cost_gbp
            )

            expected_profit = (
                selected["Expected_Net_Value"].sum()
            )

            roi = (
                expected_profit / total_cost
                if total_cost > 0 else 0
            )

            results.append({

                "Cutoff": cutoff_string,

                "Policy": policy_name,

                "Eligible Customers": customer_count,

                "Targeted Customers": targeted,

                "Retention Cost (£)": total_cost,

                "Expected Net Profit (£)": expected_profit,

                "Expected ROI (%)": roi * 100

            })

            selected["Policy"] = policy_name

            selected["Retention_Cost_GBP"] = (
                offer_cost_gbp
            )

            selections.append(selected)

    results_df = pd.DataFrame(results)

    if selections:

        selections_df = pd.concat(
            selections,
            ignore_index=True
        )

    else:

        selections_df = pd.DataFrame()

    return results_df, selections_df


results, selections = calculate_policy_results(
    working_df,
    budget_percentage,
    retention_cost_usd,
    gross_margin,
    save_rate
)


# ============================================================
# 01 — EXECUTIVE OVERVIEW
# ============================================================

st.html(
    """
    <div class="section-label">
        01 / Executive overview
    </div>
    """
)

total_customers = len(working_df)

total_targeted = int(
    results[
        results["Policy"] == "A — Recency"
    ]["Targeted Customers"].sum()
)

total_churn_risk = (
    working_df["Model_Probability"].mean() * 100
)

policy_totals = results.groupby(
    "Policy"
)["Expected Net Profit (£)"].sum()

best_policy = policy_totals.idxmax()

best_policy_profit = policy_totals.max()

c1, c2, c3, c4 = st.columns(4)

c1.metric(
    "Eligible customers",
    f"{total_customers:,}"
)

c2.metric(
    "Available targeting slots",
    f"{total_targeted:,}"
)

c3.metric(
    "Average predicted churn",
    f"{total_churn_risk:.1f}%"
)

c4.metric(
    "Highest expected profit",
    f"£{best_policy_profit:,.0f}"
)

st.caption(
    f"Evaluation scope: {selected_cutoff}"
)


# ============================================================
# 02 — TARGETING POLICY COMPARISON
# ============================================================

st.html(
    """
    <div class="section-label">
        02 / Targeting policy comparison
    </div>
    """
)

summary = results.groupby(
    "Policy",
    as_index=False
).agg({

    "Targeted Customers": "sum",

    "Retention Cost (£)": "sum",

    "Expected Net Profit (£)": "sum"

})

summary["Expected ROI (%)"] = np.where(
    summary["Retention Cost (£)"] > 0,
    (
        summary["Expected Net Profit (£)"]
        / summary["Retention Cost (£)"]
    ) * 100,
    0
)


# ============================================================
# CHART FORMATTING
# ============================================================

chart_layout = {

    "template": "plotly_dark",

    "paper_bgcolor": "#111a28",

    "plot_bgcolor": "#111a28",

    "font": {
        "family": "Arial",
        "color": "#c5ceda",
        "size": 12
    },

    "title_font": {
        "size": 15,
        "color": "#e7edf5"
    },

    "margin": {
        "l": 35,
        "r": 25,
        "t": 55,
        "b": 65
    },

    "xaxis": {
        "showgrid": False,
        "zeroline": False
    },

    "yaxis": {
        "gridcolor": "#29364a",
        "zerolinecolor": "#526176"
    },

    "legend": {
        "orientation": "h",
        "y": -0.25
    }

}


col1, col2 = st.columns(2)

with col1:

    fig_profit = px.bar(
        summary,
        x="Policy",
        y="Expected Net Profit (£)",
        title="Expected net profit",
        text_auto=",.0f"
    )

    fig_profit.update_traces(
        marker_color="#7896b5",
        marker_line_width=0,
        textposition="outside",
        cliponaxis=False
    )

    fig_profit.update_layout(
        **chart_layout
    )

    st.plotly_chart(
        fig_profit,
        use_container_width=True,
        config={"displayModeBar": False}
    )


with col2:

    fig_roi = px.bar(
        summary,
        x="Policy",
        y="Expected ROI (%)",
        title="Expected return on retention cost",
        text_auto=".1f"
    )

    fig_roi.update_traces(
        marker_color="#829d91",
        marker_line_width=0,
        textposition="outside",
        cliponaxis=False
    )

    fig_roi.update_layout(
        **chart_layout
    )

    st.plotly_chart(
        fig_roi,
        use_container_width=True,
        config={"displayModeBar": False}
    )


# ============================================================
# POLICY RESULTS TABLE
# ============================================================

st.markdown(
    "#### Policy results"
)

display_summary = summary.rename(
    columns={
        "Policy": "Targeting policy",
        "Targeted Customers": "Customers targeted",
        "Retention Cost (£)": "Campaign cost (£)",
        "Expected Net Profit (£)": "Expected profit (£)",
        "Expected ROI (%)": "Expected ROI"
    }
)

st.dataframe(
    display_summary.style.format({

        "Campaign cost (£)": "£{:,.2f}",

        "Expected profit (£)": "£{:,.2f}",

        "Expected ROI": "{:.1f}%"

    }),
    use_container_width=True,
    hide_index=True
)


# ============================================================
# BUSINESS INTERPRETATION
# ============================================================

best_row = summary.loc[
    summary["Expected Net Profit (£)"].idxmax()
]

decision_html = f"""
<div class="decision-panel">

    <div class="decision-title">
        Best-performing policy under current assumptions
    </div>

    <div class="decision-text">
        {best_row['Policy']} produces an estimated net profit of
        £{best_row['Expected Net Profit (£)']:,.2f},
        with an expected ROI of
        {best_row['Expected ROI (%)']:.1f}%.
        These estimates depend on the selected campaign
        assumptions and the historical test periods.
    </div>

</div>
"""

st.html(decision_html)


# ============================================================
# 03 — PERFORMANCE ACROSS TEST WINDOWS
# ============================================================

st.html(
    """
    <div class="section-label">
        03 / Performance across test windows
    </div>
    """
)

fig_temporal = px.bar(
    results,
    x="Cutoff",
    y="Expected Net Profit (£)",
    color="Policy",
    barmode="group",
    title="Expected net profit by evaluation window",
    color_discrete_sequence=[
        "#8297ae",
        "#789c91",
        "#c49b70"
    ],
    text_auto=".2s"
)

fig_temporal.update_layout(
    **chart_layout
)

fig_temporal.update_xaxes(
    type="category",
    categoryorder="array",
    categoryarray=sorted(results["Cutoff"].unique()),
    title="Evaluation cutoff"
)

st.plotly_chart(
    fig_temporal,
    use_container_width=True,
    config={"displayModeBar": False}
)


# ============================================================
# 04 — CUSTOMER-LEVEL ASSESSMENT
# ============================================================

st.html(
    """
    <div class="section-label">
        04 / Customer-level assessment
    </div>
    """
)

st.markdown(
    "Select a customer to examine their predicted risk and estimated retention value."
)

customer_ids = sorted(
    working_df["Customer ID"].unique()
)

customer_id = st.selectbox(
    "Customer ID",
    customer_ids,
    format_func=lambda x: str(int(x))
)

customer = working_df[
    working_df["Customer ID"] == customer_id
].iloc[0]


# ============================================================
# CUSTOMER EXPECTED VALUE
# ============================================================

customer_cutoff = customer["cutoff_date"].strftime(
    "%Y-%m-%d"
)

customer_exchange_rate = GBP_USD_RATES[
    customer_cutoff
]

customer_cost_gbp = (
    retention_cost_usd / customer_exchange_rate
)

customer_expected_value = (
    customer["Model_Probability"]
    * save_rate
    * gross_margin
    * customer["Spend_Last_90D"]
    - customer_cost_gbp
)

customer_period = working_df[
    working_df["cutoff_date"]
    == customer["cutoff_date"]
].copy()

customer_period["Expected_Net_Value"] = (
    customer_period["Model_Probability"]
    * save_rate
    * gross_margin
    * customer_period["Spend_Last_90D"]
    - customer_cost_gbp
)

customer_budget = int(
    np.floor(
        len(customer_period) * budget_percentage
    )
)

positive_candidates = customer_period[
    customer_period["Expected_Net_Value"] > 0
].sort_values(
    "Expected_Net_Value",
    ascending=False
)

selected_ids = set(
    positive_candidates.head(
        customer_budget
    )["Customer ID"]
)

is_targeted = (
    customer_id in selected_ids
    and customer_expected_value > 0
)


# ============================================================
# CUSTOMER METRICS
# ============================================================

a, b, c = st.columns(3)

a.metric(
    "Predicted churn probability",
    f"{customer['Model_Probability'] * 100:.1f}%"
)

b.metric(
    "Spend in last 90 days",
    f"£{customer['Spend_Last_90D']:,.2f}"
)

c.metric(
    "Estimated net value",
    f"£{customer_expected_value:,.2f}"
)


# ============================================================
# CUSTOMER PROFILE AND RECOMMENDATION
# ============================================================

left, right = st.columns(2)

with left:

    st.markdown(
        "#### Customer profile"
    )

    st.write(
        f"**Customer ID:** {int(customer_id)}"
    )

    st.write(
        f"**Evaluation window:** {customer_cutoff}"
    )

    st.write(
        f"**Days since last purchase:** "
        f"{int(customer['Recency'])}"
    )

    st.write(
        f"**Offer cost:** £{customer_cost_gbp:.2f}"
    )


with right:

    st.markdown(
        "#### Policy C recommendation"
    )

    if is_targeted:

        st.success(
            "TARGET — This customer has positive estimated "
            "net value and falls within the available budget."
        )

    elif customer_expected_value <= 0:

        st.error(
            "SKIP — The estimated value of retaining this "
            "customer does not cover the offer cost."
        )

    else:

        st.warning(
            "SKIP — The customer has positive estimated "
            "value but falls outside the available budget."
        )


# ============================================================
# 05 — METHODOLOGY AND ASSUMPTIONS
# ============================================================

st.divider()

st.html(
    """
    <div class="section-label">
        05 / Methodology and assumptions
    </div>
    """
)

st.html(
    """
    <div class="method-text">

        <b>Churn estimates</b><br>

        The churn probabilities come from a logistic regression
        model trained on earlier transaction periods. The figures
        displayed here are predictions for later, held-out
        evaluation windows. Adjusting the campaign controls does
        not retrain the model.

        <br><br>

        <b>Targeting policies</b><br>

        The three policies use different approaches to selecting
        customers. Policy A prioritises those who have gone longest
        without buying. Policy B ranks customers by predicted churn
        probability. Policy C estimates the potential financial
        value of an offer and prioritises customers with positive
        expected net value, within the available budget.

        <br><br>

        <b>Campaign economics</b><br>

        The calculation combines predicted churn probability,
        an assumed save rate, gross margin and spending over the
        previous 90 days. The offer cost is deducted from the
        estimated value. Offer costs are converted from USD to GBP
        using the historical exchange rate assigned to each
        evaluation period.

        <br><br>

        <b>What the figures mean</b><br>

        The save rate is an assumption rather than a result from
        a controlled campaign. The profit figures should therefore
        be treated as estimates for comparing targeting approaches,
        not as guaranteed campaign returns. Actual results would
        depend on customer response and future spending.

    </div>
    """
)


# ============================================================
# FOOTER
# ============================================================

st.divider()

st.html(
    """
    <div class="footer-text">
        RETENTION ECONOMICS &nbsp; / &nbsp;
        Customer retention and campaign analysis
    </div>
    """
)