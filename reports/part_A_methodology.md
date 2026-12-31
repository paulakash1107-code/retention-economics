# Part A — Data Cleaning and Reconciliation

## 1. Dataset Overview

The UCI Online Retail II dataset contains approximately 1 million transaction records covering December 2009 to December 2011.

The dataset was loaded from both Excel worksheets and combined into a single transaction table.

## 2. Data Quality Issues and Treatment

### Missing Customer IDs

Transactions without Customer IDs were excluded from customer-level modelling because they cannot be reliably attributed to individual customers. Their revenue impact was retained in the data-quality report.

### Cancelled Invoices

C-prefixed invoices were excluded from positive purchase transactions. Negative-quantity records were also excluded to prevent returns and operational adjustments from being treated as purchases.

### Extreme Wholesale Buyers

High-spending customers were retained. These customers represent genuine business activity and may be particularly valuable retention targets. Their spending distribution will be handled carefully during modelling.

### Customers Operating Across Multiple Countries

Customers associated with multiple countries were retained. Country diversity was captured through the `Countries_Count` feature.

### Q4 Seasonality

Quarterly revenue analysis revealed substantial Q4 seasonality. This will be considered when interpreting historical customer behaviour and evaluating model performance across time periods.

## 3. Duplicate Handling

Exact duplicate transaction rows were removed before constructing the clean transaction dataset.

## 4. Revenue Reconciliation

Original recorded revenue, deduplicated recorded revenue, clean revenue and excluded revenue were calculated separately.

The reconciliation was successful, with a difference of £0.00.

## 5. Final Outputs

- `data/processed/clean_transactions.parquet`
- `data/processed/customer_table.csv`
- `reports/data_quality_report.csv`
- `reports/exclusion_reason_report.csv`

All outputs are generated through the reproducible Python cleaning pipeline.

## 6. Limitations

Transactions without Customer IDs cannot contribute to customer-level modelling.

Wholesale spending is highly skewed, so customer value should not be interpreted using averages alone.

Historical cancellation timing must be respected when constructing features for churn prediction to prevent future-data leakage.
