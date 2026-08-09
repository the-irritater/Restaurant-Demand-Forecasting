-- ============================================================
-- SQL Schema: Restaurant Demand Intelligence System
-- Author: Sanman Kadam
-- ============================================================

DROP TABLE IF EXISTS orders;
DROP TABLE IF EXISTS daily_demand;
DROP TABLE IF EXISTS menu_items;
DROP TABLE IF EXISTS restaurants;

-- 1. Restaurants Dimension Table
CREATE TABLE restaurants (
    restaurant_id   INTEGER PRIMARY KEY,
    restaurant_type TEXT NOT NULL,
    city            TEXT DEFAULT 'Kuala Lumpur',
    seating_capacity INTEGER DEFAULT 50,
    created_at      TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- 2. Menu Items Dimension Table
CREATE TABLE menu_items (
    item_id                 INTEGER PRIMARY KEY AUTOINCREMENT,
    menu_item_name          TEXT UNIQUE NOT NULL,
    key_ingredients_tags    TEXT,
    typical_ingredient_cost REAL NOT NULL,
    observed_market_price   REAL NOT NULL
);

-- 3. Orders Fact Table (transactional)
CREATE TABLE orders (
    order_id            INTEGER PRIMARY KEY AUTOINCREMENT,
    date                TEXT NOT NULL,
    restaurant_id       INTEGER NOT NULL,
    menu_item_name      TEXT NOT NULL,
    meal_type           TEXT NOT NULL,
    actual_selling_price REAL NOT NULL,
    quantity_sold       INTEGER NOT NULL,
    has_promotion       INTEGER NOT NULL,
    special_event       INTEGER NOT NULL,
    weather_condition   TEXT NOT NULL,
    total_revenue       REAL NOT NULL,
    FOREIGN KEY (restaurant_id) REFERENCES restaurants(restaurant_id)
);

-- 4. Daily Demand Fact Table (aggregated)
CREATE TABLE daily_demand (
    demand_id        INTEGER PRIMARY KEY AUTOINCREMENT,
    date             TEXT NOT NULL,
    restaurant_id    INTEGER NOT NULL,
    restaurant_type  TEXT NOT NULL,
    meal_type        TEXT NOT NULL,
    total_orders     INTEGER NOT NULL,
    total_quantity   INTEGER NOT NULL,
    total_revenue    REAL NOT NULL,
    avg_price        REAL NOT NULL,
    has_promotion    INTEGER NOT NULL,
    special_event    INTEGER NOT NULL,
    weather_condition TEXT NOT NULL,
    day_of_week      INTEGER,
    is_weekend       INTEGER,
    month            INTEGER,
    year             INTEGER,
    FOREIGN KEY (restaurant_id) REFERENCES restaurants(restaurant_id)
);

-- Indexes for query performance
CREATE INDEX idx_orders_date ON orders(date);
CREATE INDEX idx_orders_restaurant ON orders(restaurant_id);
CREATE INDEX idx_orders_meal ON orders(meal_type);
CREATE INDEX idx_demand_date ON daily_demand(date);
CREATE INDEX idx_demand_restaurant ON daily_demand(restaurant_id);
CREATE INDEX idx_demand_meal ON daily_demand(meal_type);
CREATE INDEX idx_demand_date_rest_meal ON daily_demand(date, restaurant_id, meal_type);
