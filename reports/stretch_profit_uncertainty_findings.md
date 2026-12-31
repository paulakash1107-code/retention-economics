# Profit Uncertainty and Break-even Analysis

## Methodology

A stratified customer-level bootstrap was performed with 2,000 iterations. Customers were resampled independently within each historical test cutoff. The targeting selection process was repeated in every iteration, preserving the original per-period budget constraint.

The confidence intervals describe sampling variability conditional on the existing model predictions and campaign assumptions. They do not measure model estimation uncertainty, causal campaign effectiveness or uncertainty in the assumed save rate.

For the sensitivity analysis, save rate was varied from 5% to 50%, and gross margin from 10% to 60%. Policy C customer selection was recalculated for every combination.

## Bootstrap Results

| Policy | Mean Expected Profit | 95% Confidence Interval | Probability of Positive Profit |
|---|---:|---:|---:|
| A - Recency | -£12,140.67 | -£12,140.67 to -£12,140.67 | 0% |
| B - Churn Probability | -£11,393.44 | -£11,541.08 to -£11,234.97 | 0% |
| C - Expected Value | £27,945.41 | £23,902.61 to £33,343.56 | 100% |

Policy C remained profitable in all 2,000 bootstrap iterations. Its confidence interval remained above zero, indicating that its positive expected profit was not driven by a small number of sampled customer combinations.

Policy A showed virtually no variation because its selected campaign cost remained fixed under the resampling procedure.

## Break-even Sensitivity Analysis

The baseline assumptions were a 25% save rate and 30% gross margin. Under these assumptions, Policy C targeted 1,288 customers and generated expected net profit of £27,998.14, consistent with the original Part D simulation.

Across the tested sensitivity grid:

- The lowest expected profit was £249.47, at a 5% save rate and 10% gross margin.
- The highest expected profit was £148,414.57, at a 50% save rate and 60% gross margin.
- Every tested combination produced positive expected profit.

No break-even boundary was reached within the tested range. This should not be interpreted as proof that the strategy will remain profitable under all possible campaign conditions.

Policy C recalculates customer selection for each save-rate and margin combination. As a result, the number of targeted customers varies across scenarios rather than remaining fixed.

## Limitations

- Bootstrap intervals are conditional on fixed model predictions.
- The assumed save rate is not estimated from a randomised campaign.
- Historical churn labels do not establish causal retention outcomes.
- Results depend on the assumed retention cost, margin and currency conversion.
- The analysis uses the three available out-of-time test windows.
- Sensitivity results cover only the specified save-rate and gross-margin ranges.

## Generated Outputs

- bootstrap_profit_confidence_intervals.csv
- bootstrap_profit_distribution.png
- profit_baseline_summary.csv
- break_even_profit_grid.csv
- break_even_heatmap.png
