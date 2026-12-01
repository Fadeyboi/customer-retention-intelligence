# Data Quality and Cleaning Decisions

## Dataset

**Source:** UCI Online Retail II  
**Creator:** Daqing Chen  
**DOI:** https://doi.org/10.24432/C5CG6D  
**Period:** December 2009 – December 2011  
**Original records:** 1,067,371

## Purpose

Prepare transactional data for customer purchasing analysis, RFM segmentation and future churn prediction.

The pipeline maintains an annotated copy of all source transactions and creates a separate filtered customer purchase dataset.

## Cleaning policy

| Issue | Decision | Justification |
|---|---|---|
| Missing customer identifiers | Exclude from customer purchase dataset | Purchases cannot be assigned reliably to a known customer |
| Cancellation-coded invoices | Exclude from purchase events | Cancellations do not represent new purchases |
| Non-positive quantities | Exclude | These are not positive purchase events |
| Non-positive unit prices | Exclude | These cannot contribute positive purchase value |
| Duplicate transaction rows | Retain first occurrence in baseline | Prevent potential double counting; requires sensitivity analysis |
| Missing descriptions | Retain if other purchase fields are valid | Not required for customer-level features |
| Alphanumeric stock codes | Retain pending further review | May represent products, services or adjustments |
| Missing dates | Exclude | Cannot establish temporal customer behaviour |

## Revenue definition

Purchase value is calculated as:

`quantity × unit_price`

This is gross positive purchase value, not net revenue after returns, cancellations or other adjustments.

## Duplicate uncertainty

Identical transaction rows are not necessarily erroneous. The baseline pipeline excludes subsequent identical rows, but the effects of this assumption must be examined before final modelling.

## Limitations

- The source lacks an explicit customer churn label.
- Customer identity is missing for a significant proportion of transactions.
- Purchase inactivity does not necessarily imply permanent churn.
- Some purchases may belong to wholesale customers.
- Historical observation windows and future outcome windows must be separated to prevent data leakage.

## Reproducibility

1. Run `scripts/inspect_data.py`.
2. Run `scripts/clean_data.py`.
3. Inspect `reports/cleaning_audit.csv`.
4. Run the automated tests.
5. Load the validated tables into PostgreSQL.

## Future decisions

Investigate cancellation matching, non-product stock codes, and duplicate sensitivity before defining final customer monetary features and churn targets.

### Database precision investigation

During PostgreSQL validation, 18 records in the filtered purchase table were found with a stored unit price of £0.00, despite the Python cleaning pipeline requiring positive unit prices.

Of these records, 17 used stock code `PADS` and one used `BANK CHARGES`.

The initial PostgreSQL schema used `NUMERIC(14, 2)` for unit prices. Rounding of small positive source values is the suspected cause. The original Parquet values must be checked to confirm this.

The database schema was revised to retain six decimal places for unit prices and transaction values. Special stock codes will be reviewed separately before final customer monetary feature engineering.