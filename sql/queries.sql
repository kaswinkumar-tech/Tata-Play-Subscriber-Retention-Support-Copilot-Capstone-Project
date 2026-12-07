--Q1: Revenue by plan (successful recharges only)
SELECT
    plans.plan_name,
    SUM(recharges.amount_inr) AS total_revenue,
    ROUND(AVG(recharges.amount_inr), 2) AS avg_revenue,
    COUNT(DISTINCT recharges.subscriber_id) AS distinct_subscribers
FROM recharges
INNER JOIN subscribers 
    ON recharges.subscriber_id = subscribers.subscriber_id
INNER JOIN plans 
    ON subscribers.plan_id = plans.plan_id
WHERE recharges.status = 'success'
GROUP BY plans.plan_name
ORDER BY total_revenue DESC;

-- Q2: Subscribers who never successfully recharged
-- user LEFT JOIN with status='success' inside ON so zero-recharges stay
SELECT
    subscribers.subscriber_id,
    subscribers.tenure_months
FROM subscribers
LEFT JOIN recharges 
    ON subscribers.subscriber_id = recharges.subscriber_id
    AND recharges.status = 'success'
WHERE recharges.recharge_id IS NULL;

-- Q3: Ranking within a city
-- step 1: calculate total spend per subscriber
--step 2: compare rank ,dense rank and row number within each city
WITH sub_totals AS (
    SELECT
        subscribers.subscriber_id,
        subscribers.city,
        COALESCE(SUM(recharges.amount_inr), 0) AS total_spend
    FROM subscribers
    LEFT JOIN recharges 
        ON subscribers.subscriber_id = recharges.subscriber_id
        AND recharges.status = 'success'
    GROUP BY 
        subscribers.subscriber_id, 
        subscribers.city
)
SELECT
    subscriber_id,
    city,
    total_spend,
    RANK() OVER (PARTITION BY city ORDER BY total_spend DESC) AS rnk,
    DENSE_RANK() OVER (PARTITION BY city ORDER BY total_spend DESC) AS dense_rnk,
    ROW_NUMBER() OVER (PARTITION BY city ORDER BY total_spend DESC, subscriber_id ASC) AS row_num
FROM sub_totals;
-- Q4: Running total for subscriber TP00010
SELECT
    recharge_id,
    recharge_date,
    amount_inr,
    SUM(amount_inr) OVER (ORDER BY recharge_date, recharge_id) AS running_total
FROM recharges
WHERE subscriber_id = 'TP00010'
  AND status = 'success'
ORDER BY recharge_date, recharge_id;