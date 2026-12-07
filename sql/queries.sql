-- Q1: Revenue by plan

    SELECT p.plan_name,
           SUM(r.amount_inr) AS total_revenue,
           ROUND(AVG(r.amount_inr), 2) AS average_recharge,
           COUNT(DISTINCT r.subscriber_id) AS subscriber_count
    FROM recharges r
    INNER JOIN subscribers s ON r.subscriber_id = s.subscriber_id
    INNER JOIN plans p ON s.plan_id = p.plan_id
    WHERE r.status = 'success'
    GROUP BY p.plan_name
    ORDER BY total_revenue DESC;
    
-- Q2: Never successfully recharged

    SELECT s.subscriber_id, s.tenure_months
    FROM subscribers s
    LEFT JOIN recharges r
      ON s.subscriber_id = r.subscriber_id
      AND r.status = 'success'
    WHERE r.recharge_id IS NULL;
    
-- Q3: Ranking within each city

    WITH totals AS (
        SELECT subscriber_id, SUM(amount_inr) AS total
        FROM recharges
        WHERE status = 'success'
        GROUP BY subscriber_id
    )
    SELECT s.city, t.subscriber_id, t.total,
           RANK() OVER (
               PARTITION BY s.city ORDER BY t.total DESC
           ) AS rank_position,
           DENSE_RANK() OVER (
               PARTITION BY s.city ORDER BY t.total DESC
           ) AS dense_rank_position,
           ROW_NUMBER() OVER (
               PARTITION BY s.city
               ORDER BY t.total DESC, t.subscriber_id
           ) AS row_position
    FROM totals t
    INNER JOIN subscribers s
      ON t.subscriber_id = s.subscriber_id
    ORDER BY s.city, rank_position, t.subscriber_id;
    
-- Q4: Running total

    SELECT recharge_id, recharge_date, amount_inr,
           SUM(amount_inr) OVER (
               ORDER BY recharge_date, recharge_id
           ) AS running_total
    FROM recharges
    WHERE subscriber_id = 'TP00010'
      AND status = 'success'
    ORDER BY recharge_date, recharge_id;
    
