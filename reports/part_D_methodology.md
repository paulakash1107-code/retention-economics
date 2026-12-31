# Part D — Targeting on a Budget

## 1. Objective

The objective of Part D is to identify customers who should receive retention offers under a limited marketing budget.

Three targeting strategies are compared on three chronological out-of-time test windows. The strategies are evaluated using expected net profit and return on investment (ROI).

The central business question is not simply which customers are most likely to churn, but which customers offer the greatest expected economic value from a retention intervention.

## 2. Dataset

The simulation uses the out-of-time predictions generated in Part C.

- Total customer-cutoff observations: 12,891
- Test cutoffs:
  - 2010-12-31
  - 2011-03-31
  - 2011-06-30
- Prediction target: Churn within the next 90 days.
- Expected customer spending: Spend during the preceding 90 days.

Each customer-cutoff observation is evaluated independently.

A customer may therefore appear in multiple quarterly evaluation periods. Aggregate results represent cumulative performance across the three periods, not the performance of 1,288 distinct individuals.

## 3. Business Assumptions

The assignment's default assumptions are used:

| Parameter | Value |
|---|---:|
| Retention cost | $15 per customer |
| Gross margin | 30% |
| Save rate | 25% |
| Targeting budget | Top 10% of eligible customers |
| Expected spend | Last 90-day customer spend |

The transaction dataset uses GBP, whereas the assignment specifies retention cost in USD.

To maintain consistent units, the retention cost is converted into GBP using the historical GBP/USD exchange rate for each cutoff.

Conversion:

Retention Cost (GBP) = Retention Cost (USD) / USD per GBP

The exchange-rate assumptions are stored in the simulation configuration.

## 4. Expected Net Value

Expected net value is calculated for every customer:

Expected Net Value =
P(Churn) × Save Rate × Gross Margin × Expected Spend − Retention Cost

Where:

- P(Churn) is the logistic regression model's predicted churn probability.
- Save Rate is the assumed probability that a retention intervention prevents churn.
- Gross Margin represents the proportion of revenue retained as gross profit.
- Expected Spend is the customer's last-90-day spending.
- Retention Cost is the cost of the retention offer.

The calculation estimates the expected economic value of targeting a customer.

A positive expected net value indicates that the estimated benefit exceeds the retention cost.

## 5. Targeting Policies

### Policy A — Recency Heuristic

Customers are ranked by the number of days since their last purchase.

Customers with the highest recency values are targeted first.

This represents a simple behavioural heuristic without requiring a predictive model.

### Policy B — Churn Probability

Customers are ranked by their predicted probability of churn.

Customers with the highest predicted churn probabilities are targeted first.

This strategy prioritises churn risk without directly considering customer spending or retention economics.

### Policy C — Expected Value

Customers are ranked by their expected net value.

Only customers with positive expected net value are eligible for targeting.

Customers are selected in descending order of expected net value, subject to the targeting budget.

This strategy considers both churn probability and expected customer value.

## 6. Budget Allocation

For each cutoff:

Targeting Budget = Floor(Eligible Customers × 10%)

The budget is calculated independently for each test period.

Each policy selects customers up to this limit.

Policy C may select fewer customers if fewer customers have positive expected net value.

## 7. Financial Evaluation

### Expected Net Profit

Expected Net Profit = Sum of Selected Customers' Expected Net Values

This is the primary metric used to compare targeting policies.

### Total Retention Cost

Total Retention Cost = Number of Targeted Customers × Retention Cost per Customer

### Expected ROI

Expected ROI = Expected Net Profit / Total Retention Cost

ROI is reported as a ratio and can be multiplied by 100 to express it as a percentage.

A positive ROI indicates that expected net profit exceeds the retention expenditure.

### Historical Label-Based Profit Proxy

An additional retrospective metric is calculated using observed historical churn labels:

Historical Label Proxy =
Observed Churn Label × Save Rate × Gross Margin × Expected Spend − Retention Cost

This metric is supplementary.

It is not actual realised campaign profit because the save rate is assumed rather than measured through a controlled retention experiment.

The metric also does not establish the causal effect of a retention offer.

## 8. Results

### Aggregate Results

| Policy | Customers Targeted | Total Retention Cost | Expected Net Profit |
|---|---:|---:|---:|
| A — Recency | 1,288 | £12,140.67 | -£12,140.67 |
| B — Churn Probability | 1,288 | £12,140.67 | -£11,392.44 |
| C — Expected Value | 1,288 | £12,140.67 | £27,998.14 |

Policy C produces the highest expected net profit across all three test periods.

### Cutoff-wise Expected Net Profit

| Cutoff | Policy A | Policy B | Policy C |
|---|---:|---:|---:|
| 2010-12-31 | -£4,053.02 | -£3,714.00 | £10,844.43 |
| 2011-03-31 | -£4,051.78 | -£3,789.49 | £8,566.93 |
| 2011-06-30 | -£4,035.87 | -£3,888.94 | £8,586.78 |

Policy C produces positive expected net profit in every test period.

## 9. Business Recommendation

We recommend Policy C, the Expected Value strategy, because it generated approximately £27,998 in cumulative expected net profit across the three out-of-time test periods, outperforming both alternative targeting strategies. It prioritises customers whose estimated retention value exceeds the cost of intervention, making better use of the limited retention budget under the specified assumptions. The biggest risk is that the assumed 25% save rate may not reflect actual campaign effectiveness, so a controlled retention experiment should be conducted before deploying the strategy at scale.

## 10. Limitations

1. The 25% save rate is an assignment-provided assumption, not an experimentally measured treatment effect.
2. The model estimates churn probability, not the causal impact of a retention offer.
3. Historical customer spending is used as a proxy for future expected spending.
4. Wholesale customers and extreme spending values can influence expected customer value.
5. The historical label-based profit proxy must not be interpreted as actual campaign profit.
6. Results are accumulated across three evaluation periods, and customers may appear in multiple periods.
7. Exchange-rate conversion introduces an additional financial assumption.
8. No controlled campaign experiment was available to validate actual retention profitability.

## 11. Reproducibility

Main simulation script:

`src/targeting_simulation.py`

Input:

`data/processed/churn_model_test_predictions.parquet`

Generated outputs:

- `reports/targeting_policy_comparison.csv`
- `data/processed/targeting_customer_selections.parquet`
- `data/processed/targeting_customer_selections.csv`

The script validates its input columns, missing values, churn labels, probability ranges, spending values and duplicate customer-cutoff records before executing the simulation.