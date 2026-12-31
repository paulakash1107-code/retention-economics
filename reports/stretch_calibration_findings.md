# Temporal Calibration Analysis

## Objective

Evaluate whether probability calibration improves the
out-of-time reliability of the churn model.

## Method

A separate logistic regression model was trained using
the 30 June 2010 snapshot.

Platt scaling was fitted using the 30 September 2010
snapshot. The calibration mapping was then applied to
three subsequent, chronologically separated test windows.

No test-period labels were used during calibration.

Expected Calibration Error (ECE) was calculated using
10 quantile-based probability bins.

## Results

| Test cutoff | Raw Brier | Calibrated Brier | Raw ECE | Calibrated ECE |
|---|---:|---:|---:|---:|
| 2010-12-31 | 0.2097 | 0.2177 | 0.2004 | 0.2205 |
| 2011-03-31 | 0.1945 | 0.2034 | 0.1217 | 0.1487 |
| 2011-06-30 | 0.1877 | 0.1975 | 0.1165 | 0.1465 |
| Overall | 0.1972 | 0.2061 | 0.1458 | 0.1703 |

## Interpretation

The calibration mapping was estimated using September 2010,
when the observed churn rate was approximately
46.9%.

The combined future test population had a churn rate of
approximately 63.6%.

The overall Brier score changed from 0.1972
to 0.2061.

The overall ECE changed from 0.1458
to 0.1703.

ECE measures the weighted average difference between
observed churn frequency and predicted churn probability
across the probability bins. Lower values indicate better
calibration.

## Conclusion

Temporal Platt scaling did not improve the overall Brier score in this experiment. The original, uncalibrated probabilities performed better on Brier score and are retained as the preferred outputs.

The calibrated probabilities also had a higher overall ECE, indicating no improvement under either of the two calibration metrics.

## Limitations

- ECE depends on the number and construction of probability bins.
- The calibration experiment uses a separate model-fitting
  window from the primary Part C model.
- Evaluation is based on three historical out-of-time windows.
- These metrics do not establish future calibration performance
  under different customer behaviour.

This experiment demonstrates why probability calibration
should be validated chronologically rather than assumed
to improve model reliability.
