-- Milestone 4: read-only prerequisites, use in pgAdmin on customer_retention.
-- 1. Cleaned purchase integrity. Expected all exception columns = 0.
SELECT COUNT(*) AS purchase_rows,
       COUNT(*) FILTER (WHERE customer_id IS NULL) AS missing_customer_ids,
       COUNT(*) FILTER (WHERE invoice_date IS NULL) AS missing_dates,
       COUNT(*) FILTER (WHERE quantity <= 0) AS nonpositive_quantities,
       COUNT(*) FILTER (WHERE unit_price <= 0) AS nonpositive_prices,
       COUNT(*) FILTER (WHERE is_duplicate) AS duplicate_flags,
       COUNT(*) FILTER (WHERE is_cancellation) AS cancellation_flags
FROM customer_purchases;

-- 2. Verify key collision risk before aggregating invoice events.
SELECT customer_id, invoice_no,
       MIN(invoice_date) AS earliest_line,
       MAX(invoice_date) AS latest_line,
       MAX(invoice_date) - MIN(invoice_date) AS invoice_span
FROM customer_purchases
GROUP BY customer_id, invoice_no
HAVING MAX(invoice_date) - MIN(invoice_date) > INTERVAL '1 day'
ORDER BY invoice_span DESC
LIMIT 25;

-- 3. Snapshot-source window check.
SELECT MIN(invoice_date) AS first_invoice,
       MAX(invoice_date) AS last_invoice,
       COUNT(DISTINCT customer_id) AS customers,
       COUNT(DISTINCT (customer_id, invoice_no)) AS invoice_events
FROM customer_purchases;
