"""
Database Manager Module — SQLite Integration & Query Execution
Restaurant Demand Intelligence & Operations Optimization System
Author: Sanman Kadam
"""

import os
import sqlite3
import pandas as pd


class DatabaseManager:
    """Manages SQLite database lifecycle for the restaurant demand system."""

    def __init__(self, db_path: str = "database/restaurant_demand.db"):
        self.db_path = db_path
        os.makedirs(os.path.dirname(db_path), exist_ok=True)

    def connect(self):
        return sqlite3.connect(self.db_path)

    def execute_sql_file(self, sql_path: str):
        """Execute a .sql file against the database."""
        with open(sql_path, "r") as f:
            sql = f.read()
        conn = self.connect()
        conn.executescript(sql)
        conn.commit()
        conn.close()

    def query(self, sql: str) -> pd.DataFrame:
        """Run a SELECT query and return a DataFrame."""
        conn = self.connect()
        df = pd.read_sql_query(sql, conn)
        conn.close()
        return df

    def insert_dataframe(self, df: pd.DataFrame, table_name: str, if_exists: str = "append"):
        """Insert a DataFrame into a database table."""
        conn = self.connect()
        df.to_sql(table_name, conn, if_exists=if_exists, index=False)
        conn.close()

    def populate_all(self, df_clean: pd.DataFrame, df_demand: pd.DataFrame):
        """Populate all database tables from cleaned and aggregated DataFrames."""
        # Execute DDL
        self.execute_sql_file("sql/create_tables.sql")

        conn = self.connect()

        # Restaurants dimension
        rest_df = df_clean[["restaurant_id", "restaurant_type"]].drop_duplicates()
        rest_df["city"] = "Kuala Lumpur"
        rest_df["seating_capacity"] = 50
        rest_df.to_sql("restaurants", conn, if_exists="append", index=False)

        # Menu items dimension
        menu_df = df_clean[
            ["menu_item_name", "key_ingredients_tags", "typical_ingredient_cost", "observed_market_price"]
        ].drop_duplicates("menu_item_name")
        menu_df.to_sql("menu_items", conn, if_exists="append", index=False)

        # Orders fact
        orders_cols = [
            "restaurant_id", "menu_item_name", "meal_type",
            "actual_selling_price", "quantity_sold", "has_promotion",
            "special_event", "weather_condition", "total_revenue",
        ]
        orders_db = df_clean[orders_cols].copy()
        orders_db["date"] = df_clean["date"].dt.strftime("%Y-%m-%d")
        orders_db.to_sql("orders", conn, if_exists="append", index=False)

        # Daily demand fact
        demand_db = df_demand.copy()
        demand_db["date"] = pd.to_datetime(demand_db["date"]).dt.strftime("%Y-%m-%d")
        demand_db["avg_price"] = demand_db["avg_price"].fillna(0.0)
        demand_db["total_revenue"] = demand_db["total_revenue"].fillna(0.0)
        demand_db["total_quantity"] = demand_db["total_quantity"].fillna(0).astype(int)
        demand_db["total_orders"] = demand_db["total_orders"].fillna(0).astype(int)

        cols_to_insert = [
            "date", "restaurant_id", "restaurant_type", "meal_type",
            "total_orders", "total_quantity", "total_revenue", "avg_price",
            "has_promotion", "special_event", "weather_condition",
        ]
        existing = [c for c in cols_to_insert if c in demand_db.columns]
        for c in ["day_of_week", "is_weekend", "month", "year"]:
            if c in demand_db.columns:
                existing.append(c)
        demand_db[existing].to_sql("daily_demand", conn, if_exists="append", index=False)

        conn.commit()
        conn.close()

        # Execute views
        if os.path.exists("sql/views.sql"):
            self.execute_sql_file("sql/views.sql")

    def get_table_names(self):
        conn = self.connect()
        cursor = conn.cursor()
        cursor.execute("SELECT name FROM sqlite_master WHERE type='table';")
        tables = [row[0] for row in cursor.fetchall()]
        conn.close()
        return tables
