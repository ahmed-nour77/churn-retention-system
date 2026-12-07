-- =====================================================================
-- Customer Churn Intelligence - SQL Analysis (SQLite)
-- Run all queries with:  python src/run_sql.py
-- Each query starts with "-- name:" and is saved to outputs/sql_results/<name>.csv
-- =====================================================================

-- ---------------------------------------------------------------------
-- Setup: one row per customer with their current status
-- ---------------------------------------------------------------------
DROP VIEW IF EXISTS v_customer_status;
CREATE VIEW v_customer_status AS
WITH ranked AS (
    SELECT s.*,
           ROW_NUMBER() OVER (PARTITION BY customer_id
                              ORDER BY start_date DESC, subscription_id DESC) AS rn
    FROM subscriptions s
),
promo AS (
    SELECT customer_id, MAX(promo_months > 0) AS had_promo
    FROM subscriptions
    GROUP BY customer_id
)
SELECT c.customer_id,
       c.full_name,
       c.signup_date,
       c.customer_type,
       c.acquisition_channel,
       CASE LOWER(TRIM(c.region))              -- fix inconsistent region spelling
            WHEN 'alex' THEN 'Alexandria'
            WHEN 'alexandria' THEN 'Alexandria'
            WHEN 'cairo' THEN 'Cairo'
            WHEN 'giza' THEN 'Giza'
            WHEN 'delta' THEN 'Delta'
            WHEN 'canal' THEN 'Canal'
            WHEN 'upper egypt' THEN 'Upper Egypt'
       END AS region,
       r.plan_type      AS current_plan,
       r.contract_type,
       r.auto_renew,
       r.list_price,
       p.had_promo,
       CASE WHEN r.status = 'Cancelled' THEN 1 ELSE 0 END AS churned,
       CASE WHEN r.status = 'Cancelled' THEN r.end_date END AS churn_date,
       COALESCE(CASE WHEN r.status = 'Cancelled' THEN r.end_date END, '2025-12-31') AS last_date,
       ROUND((julianday(COALESCE(CASE WHEN r.status = 'Cancelled' THEN r.end_date END, '2025-12-31'))
              - julianday(c.signup_date)) / 30.44, 1) AS tenure_months
FROM customers c
JOIN ranked r ON r.customer_id = c.customer_id AND r.rn = 1
JOIN promo  p ON p.customer_id = c.customer_id;


-- name: 01_overall_kpis
-- question: How many customers do we have, and what share have churned?
SELECT COUNT(*)                                   AS total_customers,
       SUM(churned)                               AS churned_customers,
       COUNT(*) - SUM(churned)                    AS active_customers,
       ROUND(100.0 * AVG(churned), 1)             AS churn_rate_pct,
       ROUND(AVG(tenure_months), 1)               AS avg_tenure_months,
       ROUND(SUM(CASE WHEN churned = 0 THEN list_price END), 0) AS active_mrr_usd
FROM v_customer_status;


-- name: 02_monthly_churn_trend
-- question: How does the monthly churn rate change over time?
WITH active AS (
    SELECT month, COUNT(DISTINCT customer_id) AS active_customers
    FROM usage_monthly
    GROUP BY month
),
churn AS (
    SELECT SUBSTR(churn_date, 1, 7) AS month, COUNT(*) AS churned
    FROM v_customer_status
    WHERE churned = 1
    GROUP BY 1
)
SELECT a.month,
       a.active_customers,
       COALESCE(c.churned, 0) AS churned,
       ROUND(100.0 * COALESCE(c.churned, 0) / a.active_customers, 2) AS churn_rate_pct
FROM active a
LEFT JOIN churn c USING (month)
WHERE a.month >= '2022-01'
ORDER BY a.month;


-- name: 03_churn_by_contract
-- question: Which contract types churn the most?
SELECT contract_type,
       COUNT(*) AS customers,
       SUM(churned) AS churned,
       ROUND(100.0 * AVG(churned), 1) AS churn_rate_pct
FROM v_customer_status
GROUP BY contract_type
ORDER BY churn_rate_pct DESC;


-- name: 04_churn_by_plan
-- question: Which subscription plans churn the most?
SELECT current_plan,
       COUNT(*) AS customers,
       SUM(churned) AS churned,
       ROUND(100.0 * AVG(churned), 1) AS churn_rate_pct,
       ROUND(AVG(list_price), 2) AS avg_price
FROM v_customer_status
GROUP BY current_plan
ORDER BY churn_rate_pct DESC;


-- name: 05_churn_by_customer_type
-- question: Which customer segments churn the most?
SELECT customer_type,
       COUNT(*) AS customers,
       SUM(churned) AS churned,
       ROUND(100.0 * AVG(churned), 1) AS churn_rate_pct
FROM v_customer_status
GROUP BY customer_type
ORDER BY churn_rate_pct DESC;


-- name: 06_churn_by_channel
-- question: Do customers from some acquisition channels churn more?
SELECT acquisition_channel,
       COUNT(*) AS customers,
       ROUND(100.0 * AVG(churned), 1) AS churn_rate_pct,
       ROUND(100.0 * AVG(had_promo), 1) AS pct_with_promo
FROM v_customer_status
GROUP BY acquisition_channel
ORDER BY churn_rate_pct DESC;


-- name: 07_churn_by_region
-- question: Is churn different across regions? (region spelling cleaned in the view)
SELECT region,
       COUNT(*) AS customers,
       ROUND(100.0 * AVG(churned), 1) AS churn_rate_pct
FROM v_customer_status
GROUP BY region
ORDER BY churn_rate_pct DESC;


-- name: 08_churn_by_tenure
-- question: When in the customer lifetime does churn happen?
SELECT CASE WHEN tenure_months < 3  THEN '1) 0-3 months'
            WHEN tenure_months < 6  THEN '2) 3-6 months'
            WHEN tenure_months < 12 THEN '3) 6-12 months'
            WHEN tenure_months < 24 THEN '4) 12-24 months'
            ELSE '5) 24+ months' END AS tenure_bucket,
       COUNT(*) AS customers,
       SUM(churned) AS churned,
       ROUND(100.0 * AVG(churned), 1) AS churn_rate_pct
FROM v_customer_status
GROUP BY tenure_bucket
ORDER BY tenure_bucket;


-- name: 09_promo_and_autorenew
-- question: Do welcome discounts and auto-renew affect churn?
SELECT CASE WHEN had_promo = 1 THEN 'Had 50% promo' ELSE 'No promo' END AS promo,
       CASE WHEN auto_renew = 1 THEN 'Auto-renew ON' ELSE 'Auto-renew OFF' END AS auto_renew,
       COUNT(*) AS customers,
       ROUND(100.0 * AVG(churned), 1) AS churn_rate_pct
FROM v_customer_status
GROUP BY 1, 2
ORDER BY churn_rate_pct DESC;


-- name: 10_failed_payments
-- question: Are failed payments linked to churn? (payment method cleaned with COALESCE)
WITH f AS (
    SELECT customer_id,
           SUM(status = 'Failed') AS failed_payments,
           MAX(payment_method) AS payment_method
    FROM transactions
    GROUP BY customer_id
)
SELECT COALESCE(f.payment_method, 'Unknown') AS payment_method,
       COUNT(*) AS customers,
       ROUND(100.0 * AVG(f.failed_payments > 0), 1) AS pct_with_failed_payment,
       ROUND(100.0 * AVG(v.churned), 1) AS churn_rate_pct
FROM v_customer_status v
LEFT JOIN f USING (customer_id)
GROUP BY 1
ORDER BY churn_rate_pct DESC;


-- name: 11_support_tickets_last_90_days
-- question: Do customers who contact support more often churn more?
-- note: 'Cancellation' tickets are excluded - they are a result of churn, not a cause (leakage)
WITH t AS (
    SELECT v.customer_id, COUNT(k.ticket_id) AS tickets_90d
    FROM v_customer_status v
    LEFT JOIN support_tickets k
           ON k.customer_id = v.customer_id
          AND LOWER(k.category) <> 'cancellation'
          AND julianday(k.created_at) BETWEEN julianday(v.last_date) - 90 AND julianday(v.last_date)
    GROUP BY v.customer_id
)
SELECT CASE WHEN tickets_90d = 0 THEN '0 tickets'
            WHEN tickets_90d = 1 THEN '1 ticket'
            WHEN tickets_90d = 2 THEN '2 tickets'
            ELSE '3+ tickets' END AS tickets_last_90d,
       COUNT(*) AS customers,
       ROUND(100.0 * AVG(v.churned), 1) AS churn_rate_pct
FROM t
JOIN v_customer_status v USING (customer_id)
GROUP BY 1
ORDER BY 1;


-- name: 12_satisfaction
-- question: Are churned customers less satisfied with support? (all time vs last 90 days)
SELECT CASE WHEN v.churned = 1 THEN 'Churned' ELSE 'Retained' END AS status,
       CASE WHEN julianday(k.created_at) >= julianday(v.last_date) - 90
            THEN 'Last 90 days' ELSE 'Earlier' END AS period,
       COUNT(k.satisfaction_score) AS rated_tickets,
       ROUND(AVG(k.satisfaction_score), 2) AS avg_satisfaction,
       ROUND(100.0 * AVG(k.satisfaction_score <= 2), 1) AS pct_low_scores,
       ROUND(AVG(k.resolution_hours), 1) AS avg_resolution_hours
FROM support_tickets k
JOIN v_customer_status v USING (customer_id)
WHERE k.satisfaction_score IS NOT NULL
GROUP BY 1, 2
ORDER BY 2, 1;


-- name: 13_usage_before_churn
-- question: Does usage drop in the months before a customer leaves? (early-warning signal)
WITH ordered AS (
    SELECT u.customer_id,
           CASE WHEN u.hours_watched < 0 THEN NULL ELSE u.hours_watched END AS hours,  -- fix negatives
           u.active_days,
           ROW_NUMBER() OVER (PARTITION BY u.customer_id ORDER BY u.month DESC) - 1 AS months_before_end
    FROM usage_monthly u
)
SELECT o.months_before_end,
       ROUND(AVG(CASE WHEN v.churned = 1 THEN o.hours END), 1) AS churned_avg_hours,
       ROUND(AVG(CASE WHEN v.churned = 0 THEN o.hours END), 1) AS retained_avg_hours,
       ROUND(AVG(CASE WHEN v.churned = 1 THEN o.active_days END), 1) AS churned_avg_active_days,
       ROUND(AVG(CASE WHEN v.churned = 0 THEN o.active_days END), 1) AS retained_avg_active_days
FROM ordered o
JOIN v_customer_status v USING (customer_id)
WHERE o.months_before_end <= 6
  AND v.tenure_months >= 8
GROUP BY o.months_before_end
ORDER BY o.months_before_end DESC;


-- name: 14_cancellation_reasons
-- question: Why do customers say they leave?
SELECT COALESCE(cancellation_reason, 'Not provided') AS reason,
       COUNT(*) AS customers,
       ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 1) AS pct_of_churned
FROM subscriptions
WHERE status = 'Cancelled'
GROUP BY 1
ORDER BY customers DESC;


-- name: 15_revenue_lost_by_year
-- question: How much monthly recurring revenue (MRR) did we lose to churn each year?
SELECT SUBSTR(churn_date, 1, 4) AS year,
       COUNT(*) AS churned_customers,
       ROUND(SUM(list_price), 0) AS mrr_lost_usd,
       ROUND(SUM(list_price) * 12, 0) AS annual_revenue_lost_usd
FROM v_customer_status
WHERE churned = 1
GROUP BY year
ORDER BY year;


-- name: 16_price_increase_impact
-- question: Did the July 2024 price increase (Standard and Premium only) raise churn?
WITH active AS (
    SELECT u.month, s.plan_type, COUNT(DISTINCT u.customer_id) AS active_customers
    FROM usage_monthly u
    JOIN subscriptions s
      ON s.customer_id = u.customer_id
     AND u.month BETWEEN SUBSTR(s.start_date, 1, 7) AND COALESCE(SUBSTR(s.end_date, 1, 7), '9999-12')
    WHERE u.month BETWEEN '2024-01' AND '2024-12'
    GROUP BY u.month, s.plan_type
),
churn AS (
    SELECT SUBSTR(end_date, 1, 7) AS month, plan_type, COUNT(*) AS churned
    FROM subscriptions
    WHERE status = 'Cancelled'
    GROUP BY 1, 2
)
SELECT CASE WHEN a.month < '2024-07' THEN '1) Jan-Jun 2024 (before)'
            WHEN a.month < '2024-10' THEN '2) Jul-Sep 2024 (after increase)'
            ELSE '3) Oct-Dec 2024 (later)' END AS period,
       a.plan_type,
       ROUND(100.0 * SUM(COALESCE(c.churned, 0)) / SUM(a.active_customers), 2) AS avg_monthly_churn_pct
FROM active a
LEFT JOIN churn c ON c.month = a.month AND c.plan_type = a.plan_type
GROUP BY 1, 2
ORDER BY 2, 1;


-- name: 17_support_load_by_month
-- question: What happened to support during the March-April 2025 outage?
SELECT SUBSTR(created_at, 1, 7) AS month,
       COUNT(*) AS tickets,
       SUM(LOWER(category) = 'technical') AS technical_tickets,
       ROUND(AVG(resolution_hours), 1) AS avg_resolution_hours,
       ROUND(AVG(satisfaction_score), 2) AS avg_satisfaction
FROM support_tickets
WHERE created_at BETWEEN '2024-10-01' AND '2025-08-31'
GROUP BY 1
ORDER BY 1;


-- name: 18_rule_based_high_risk
-- question: Before any ML - which active customers look risky by simple business rules?
WITH recent_usage AS (
    SELECT customer_id, AVG(CASE WHEN hours_watched >= 0 THEN hours_watched END) AS avg_hours_3m
    FROM usage_monthly
    WHERE month >= '2025-10'
    GROUP BY customer_id
),
recent_tickets AS (
    SELECT customer_id, COUNT(*) AS tickets_90d
    FROM support_tickets
    WHERE created_at >= '2025-10-02'
    GROUP BY customer_id
)
SELECT v.customer_id,
       v.full_name,
       v.customer_type,
       v.current_plan,
       v.contract_type,
       v.tenure_months,
       ROUND(u.avg_hours_3m, 1) AS avg_hours_3m,
       COALESCE(t.tickets_90d, 0) AS tickets_90d,
       v.list_price AS monthly_value_usd
FROM v_customer_status v
JOIN recent_usage u USING (customer_id)
LEFT JOIN recent_tickets t USING (customer_id)
WHERE v.churned = 0
  AND v.contract_type = 'Monthly'
  AND u.avg_hours_3m < 5
  AND COALESCE(t.tickets_90d, 0) >= 1
ORDER BY u.avg_hours_3m ASC, tickets_90d DESC;