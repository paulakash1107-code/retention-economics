# Customer Population and Feature Drift Analysis

## Objective

Examine changes in customer behaviour across historical prediction windows using Population Stability Index (PSI) and the two-sample Kolmogorov–Smirnov (KS) statistic.

## Methodology

The combined June and September 2010 snapshots were used as the reference population.

Each of the three subsequent test windows was compared independently against this reference.

PSI was calculated using quantile-based bins derived from the reference population. KS statistics were calculated using the two-sample distribution comparison.

A separate diagnostic compared the December 2010 snapshot against the available non-Q4 snapshots.

## Temporal Drift Results

The largest distribution changes were observed in Recency and Customer_Age_Days.

Recency PSI values were:

- December 2010: 1.2542
- March 2011: 0.2879
- June 2011: 0.4413

Customer_Age_Days PSI values were:

- December 2010: 0.6158
- March 2011: 0.8385
- June 2011: 1.1564

In contrast, Frequency, Monetary, Total_Quantity and Average_Order_Value showed relatively low PSI values across the test windows.

Recent purchasing activity also showed some distribution changes, particularly in the 90-day order and spending features during March and June 2011.

## Q4 Comparison

The December 2010 snapshot was compared against the combined non-Q4 snapshots.

Recency showed substantial distribution differences, with PSI of 1.2066.

Customer_Age_Days showed moderate drift, with PSI of 0.1633.

The remaining features had PSI values below 0.10.

This suggests that the December snapshot differed primarily in customer inactivity and observed tenure.

The comparison is exploratory because it uses one Q4 snapshot and combines multiple non-Q4 periods.

## Interpretation

The drift results indicate that customer composition and purchasing activity were not completely stationary throughout the backtest.

The relatively stable monetary and frequency distributions contrast with the substantial changes in recency and observed customer tenure.

This distinction is relevant to the churn model because its predictions depend on historical customer behaviour.

The drift results may help explain why probability calibration learned from an earlier period did not transfer effectively to later periods.

However, drift alone does not establish the cause of changes in model performance.

## Limitations

- PSI thresholds are descriptive heuristics rather than universal statistical boundaries.
- KS p-values are sensitive to sample size.
- The snapshots contain repeated customers across different cutoffs.
- The Q4 comparison uses only one December snapshot.
- Distribution differences do not establish causal relationships.

## Conclusion

The strongest population changes occurred in Recency and Customer_Age_Days.

The findings support monitoring these features when deploying the churn model on future customer populations.