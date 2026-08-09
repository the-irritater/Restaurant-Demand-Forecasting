-- ============================================================
-- SQL Schema: Restaurant Demand Intelligence & Operations System
-- Author: Sanman Kadam
-- ============================================================

DROP TABLE IF EXISTS orders;
DROP TABLE IF EXISTS daily_demand;
DROP TABLE IF EXISTS menu_items;
DROP TABLE IF EXISTS restaurants;

-- 1. Restaurants Dimension Table
CREATE TABLE restaurants (
    restaurant_id    INTEGER PRIMARY KEY,
    restaurant_type  TEXT NOT NULL CHECK(restaurant_type IN ('Casual Dining', 'Fine Dining', 'Food Stall', 'Cafe', 'Kopitiam')),
    city             TEXT DEFAULT 'Kuala Lumpur',
    seating_capacity INTEGER DEFAULT 50 CHECK(seating_capacity > 0),
    created_at       TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- 2. Menu Items Dimension Table
CREATE TABLE menu_items (
    item_id                 INTEGER PRIMARY KEY AUTOINCREMENT,
    menu_item_name          TEXT UNIQUE NOT NULL,
    key_ingredients_tags    TEXT,
    typical_ingredient_cost REAL NOT NULL CHECK(typical_ingredient_cost >= 0),
    observed_market_price   REAL NOT NULL CHECK(observed_market_price >= 0)
);

-- 3. Orders Fact Table (Transactional)
CREATE TABLE orders (
    order_id             INTEGER PRIMARY KEY AUTOINCREMENT,
    date                 TEXT NOT NULL,
    restaurant_id        INTEGER NOT NULL,
    menu_item_name       TEXT NOT NULL,
    meal_type            TEXT NOT NULL CHECK(meal_type IN ('Breakfast', 'Lunch', 'Dinner')),
    actual_selling_price REAL NOT NULL CHECK(actual_selling_price >= 0),
    quantity_sold        INTEGER NOT NULL CHECK(quantity_sold >= 0),
    has_promotion        INTEGER NOT NULL CHECK(has_promotion IN (0, 1)),
    special_event        INTEGER NOT NULL CHECK(special_event IN (0, 1)),
    weather_condition    TEXT NOT NULL CHECK(weather_condition IN ('Sunny', 'Cloudy', 'Rainy')),
    total_revenue        REAL NOT NULL CHECK(total_revenue >= 0),
    FOREIGN KEY (restaurant_id) REFERENCES restaurants(restaurant_id)
);

-- 4. Daily Demand Fact Table (Aggregated)
CREATE TABLE daily_demand (
    demand_id         INTEGER PRIMARY KEY AUTOINCREMENT,
    date              TEXT NOT NULL,
    restaurant_id     INTEGER NOT NULL,
    restaurant_type   TEXT NOT NULL,
    meal_type         TEXT NOT NULL CHECK(meal_type IN ('Breakfast', 'Lunch', 'Dinner')),
    total_orders      INTEGER NOT NULL CHECK(total_orders >= 0),
    total_quantity    INTEGER NOT NULL CHECK(total_quantity >= 0),
    total_revenue     REAL NOT NULL CHECK(total_revenue >= 0),
    avg_price         REAL NOT NULL CHECK(avg_price >= 0),
    has_promotion     INTEGER NOT NULL CHECK(has_promotion IN (0, 1)),
    special_event     INTEGER NOT NULL CHECK(special_event IN (0, 1)),
    weather_condition TEXT NOT NULL CHECK(weather_condition IN ('Sunny', 'Cloudy', 'Rainy')),
    day_of_week       INTEGER CHECK(day_of_week BETWEEN 0 AND 6),
    is_weekend        INTEGER CHECK(is_weekend IN (0, 1)),
    month             INTEGER CHECK(month BETWEEN 1 AND 12),
    year              INTEGER CHECK(year >= 2020),
    UNIQUE(date, restaurant_id, meal_type),
    FOREIGN KEY (restaurant_id) REFERENCES restaurants(restaurant_id)
);

-- Query Optimization Indexes
CREATE INDEX idx_orders_date ON orders(date);
CREATE INDEX idx_orders_restaurant ON orders(restaurant_id);
CREATE INDEX idx_orders_meal ON orders(meal_type);
CREATE INDEX idx_demand_date ON daily_demand(date);
CREATE INDEX idx_demand_restaurant ON daily_demand(restaurant_id);
CREATE INDEX idx_demand_meal ON daily_demand(meal_type);
CREATE INDEX idx_demand_composite ON daily_demand(date, restaurant_id, meal_type);
