-- ============================================================
-- Analytical SQL Queries — Restaurant Demand Intelligence
-- Author: Sanman Kadam
-- ============================================================

-- ── Q1: Overall KPIs ──────────────────────────────────────────
SELECT
    COUNT(order_id)                   AS total_transactions,
    SUM(quantity_sold)                AS total_items_sold,
    ROUND(SUM(total_revenue), 2)     AS total_revenue,
    ROUND(AVG(total_revenue), 2)     AS avg_transaction_value,
    ROUND(AVG(actual_selling_price), 2) AS avg_item_price
FROM orders;

-- ── Q2: Restaurant Performance Ranking ────────────────────────
SELECT
    o.restaurant_id,
    r.restaurant_type,
    COUNT(o.order_id)                AS total_orders,
    SUM(o.quantity_sold)             AS total_quantity,
    ROUND(SUM(o.total_revenue), 2)  AS total_revenue,
    ROUND(AVG(o.total_revenue), 2)  AS avg_daily_revenue
FROM orders o
JOIN restaurants r ON o.restaurant_id = r.restaurant_id
GROUP BY o.restaurant_id, r.restaurant_type
ORDER BY total_revenue DESC;

-- ── Q3: Meal Type Demand & Revenue ────────────────────────────
SELECT
    meal_type,
    COUNT(order_id)                  AS total_orders,
    SUM(quantity_sold)               AS total_quantity,
    ROUND(SUM(total_revenue), 2)    AS total_revenue,
    ROUND(AVG(quantity_sold), 2)    AS avg_items_per_order
FROM orders
GROUP BY meal_type
ORDER BY total_quantity DESC;

-- ── Q4: Weather Condition Impact on Demand ────────────────────
SELECT
    weather_condition,
    COUNT(demand_id)                 AS total_slots,
    SUM(total_quantity)              AS total_quantity,
    ROUND(AVG(total_quantity), 2)   AS avg_demand_per_slot,
    ROUND(SUM(total_revenue), 2)   AS total_revenue
FROM daily_demand
GROUP BY weather_condition
ORDER BY avg_demand_per_slot DESC;

-- ── Q5: Promotion Uplift Analysis ─────────────────────────────
SELECT
    CASE WHEN has_promotion = 1
         THEN 'Promotion Active'
         ELSE 'No Promotion'
    END AS promo_status,
    COUNT(demand_id)                 AS total_slots,
    SUM(total_quantity)              AS total_quantity,
    ROUND(AVG(total_quantity), 2)   AS avg_demand_per_slot,
    ROUND(SUM(total_revenue), 2)   AS total_revenue,
    ROUND(AVG(total_revenue), 2)   AS avg_slot_revenue
FROM daily_demand
GROUP BY has_promotion;

-- ── Q6: Weekend vs Weekday Demand ─────────────────────────────
SELECT
    CASE WHEN is_weekend = 1
         THEN 'Weekend'
         ELSE 'Weekday'
    END AS day_type,
    COUNT(demand_id)                 AS aggregate_slots,
    SUM(total_quantity)              AS total_quantity,
    ROUND(AVG(total_quantity), 2)   AS avg_demand_per_slot,
    ROUND(SUM(total_revenue), 2)   AS total_revenue
FROM daily_demand
GROUP BY is_weekend;

-- ── Q7: Top 10 Menu Items by Volume ──────────────────────────
SELECT
    menu_item_name,
    COUNT(order_id)                  AS order_frequency,
    SUM(quantity_sold)               AS total_quantity_sold,
    ROUND(SUM(total_revenue), 2)    AS total_revenue,
    ROUND(AVG(actual_selling_price), 2) AS avg_price
FROM orders
GROUP BY menu_item_name
ORDER BY total_quantity_sold DESC
LIMIT 10;

-- ── Q8: Monthly Demand Trend ──────────────────────────────────
SELECT
    year,
    month,
    SUM(total_quantity)              AS monthly_quantity,
    ROUND(SUM(total_revenue), 2)   AS monthly_revenue,
    ROUND(AVG(total_quantity), 2)  AS avg_daily_demand,
    COUNT(DISTINCT restaurant_id)  AS active_restaurants
FROM daily_demand
GROUP BY year, month
ORDER BY year, month;

-- ── Q9: Under/Over-Performing Restaurants ─────────────────────
WITH restaurant_metrics AS (
    SELECT
        restaurant_id,
        restaurant_type,
        ROUND(AVG(total_quantity), 2) AS avg_demand,
        ROUND(SUM(total_revenue), 2) AS total_revenue
    FROM daily_demand
    GROUP BY restaurant_id, restaurant_type
),
overall_avg AS (
    SELECT ROUND(AVG(avg_demand), 2) AS global_avg FROM restaurant_metrics
)
SELECT
    rm.restaurant_id,
    rm.restaurant_type,
    rm.avg_demand,
    rm.total_revenue,
    oa.global_avg,
    CASE
        WHEN rm.avg_demand >= oa.global_avg * 1.15 THEN 'OVER-PERFORMING (+15%+)'
        WHEN rm.avg_demand <= oa.global_avg * 0.85 THEN 'UNDER-PERFORMING (-15%+)'
        ELSE 'ON TRACK'
    END AS performance_status
FROM restaurant_metrics rm
CROSS JOIN overall_avg oa
ORDER BY rm.avg_demand DESC;

-- ── Q10: High-Demand Risk Slots ───────────────────────────────
SELECT
    date,
    restaurant_id,
    meal_type,
    weather_condition,
    has_promotion,
    total_quantity,
    CASE
        WHEN total_quantity >= 700 THEN 'VERY HIGH — Overstaffing/Stockout Risk'
        WHEN total_quantity >= 400 THEN 'HIGH — Pre-Prep Required'
        WHEN total_quantity >= 200 THEN 'MEDIUM — Standard Operations'
        ELSE 'LOW — Minimal Staffing'
    END AS demand_risk_level
FROM daily_demand
ORDER BY total_quantity DESC
LIMIT 20;
