-- ============================================================
-- Analytical Views — Restaurant Demand Intelligence
-- Author: Sanman Kadam
-- ============================================================

DROP VIEW IF EXISTS vw_daily_restaurant_summary;
DROP VIEW IF EXISTS vw_mealtype_demand;
DROP VIEW IF EXISTS vw_staffing_requirements;
DROP VIEW IF EXISTS vw_restaurant_performance;

-- 1. Daily Restaurant Summary View
CREATE VIEW vw_daily_restaurant_summary AS
SELECT
    d.date,
    d.restaurant_id,
    r.restaurant_type,
    d.year,
    d.month,
    d.day_of_week,
    d.is_weekend,
    SUM(d.total_orders)             AS daily_total_orders,
    SUM(d.total_quantity)           AS daily_total_quantity,
    ROUND(SUM(d.total_revenue), 2) AS daily_total_revenue,
    ROUND(AVG(d.avg_price), 2)     AS avg_price,
    MAX(d.has_promotion)            AS promo_active
FROM daily_demand d
JOIN restaurants r ON d.restaurant_id = r.restaurant_id
GROUP BY d.date, d.restaurant_id;

-- 2. Meal Type & Context Demand View
CREATE VIEW vw_mealtype_demand AS
SELECT
    d.meal_type,
    d.weather_condition,
    d.has_promotion,
    d.is_weekend,
    COUNT(d.demand_id)               AS total_slots,
    SUM(d.total_quantity)            AS total_quantity,
    ROUND(AVG(d.total_quantity), 2) AS avg_demand_per_slot,
    ROUND(SUM(d.total_revenue), 2) AS total_revenue
FROM daily_demand d
GROUP BY d.meal_type, d.weather_condition, d.has_promotion, d.is_weekend;

-- 3. Staffing Requirements View
CREATE VIEW vw_staffing_requirements AS
SELECT
    d.demand_id,
    d.date,
    d.restaurant_id,
    d.meal_type,
    d.total_quantity AS expected_demand,
    CASE
        WHEN d.total_quantity < 200  THEN 'LOW'
        WHEN d.total_quantity < 400  THEN 'MEDIUM'
        WHEN d.total_quantity < 700  THEN 'HIGH'
        ELSE 'VERY HIGH'
    END AS demand_level,
    CAST(CEIL(d.total_quantity / 50.0) AS INTEGER)     AS base_staff,
    CAST(CEIL(d.total_quantity / 50.0) AS INTEGER) +
        CASE
            WHEN d.total_quantity < 200  THEN 0
            WHEN d.total_quantity < 400  THEN 1
            WHEN d.total_quantity < 700  THEN 2
            ELSE 3
        END +
        CAST(CEIL(CEIL(d.total_quantity / 50.0) * 0.10) AS INTEGER) AS recommended_staff,
    ROUND(d.total_quantity * 1.25, 2)                  AS estimated_ingredient_kg
FROM daily_demand d;

-- 4. Restaurant Performance Classification View
CREATE VIEW vw_restaurant_performance AS
WITH metrics AS (
    SELECT
        restaurant_id,
        restaurant_type,
        ROUND(AVG(total_quantity), 2)  AS avg_daily_demand,
        ROUND(SUM(total_revenue), 2)  AS total_revenue,
        COUNT(demand_id)              AS total_slots
    FROM daily_demand
    GROUP BY restaurant_id, restaurant_type
),
benchmarks AS (
    SELECT AVG(avg_daily_demand) AS global_avg FROM metrics
)
SELECT
    m.restaurant_id,
    m.restaurant_type,
    m.avg_daily_demand,
    m.total_revenue,
    m.total_slots,
    b.global_avg,
    ROUND((m.avg_daily_demand - b.global_avg) / b.global_avg * 100, 1) AS pct_vs_average,
    CASE
        WHEN m.avg_daily_demand >= b.global_avg * 1.15 THEN 'OVER-PERFORMING'
        WHEN m.avg_daily_demand <= b.global_avg * 0.85 THEN 'UNDER-PERFORMING'
        ELSE 'ON TRACK'
    END AS performance_status
FROM metrics m
CROSS JOIN benchmarks b
ORDER BY m.avg_daily_demand DESC;
