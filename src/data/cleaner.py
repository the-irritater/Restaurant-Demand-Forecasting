"""
Data Cleaning Module — ETL Transformation Pipeline
Restaurant Demand Intelligence & Operations Optimization System
Author: Sanman Kadam
"""

import pandas as pd
import numpy as np


def clean_orders(df: pd.DataFrame) -> pd.DataFrame:
    """Full cleaning pipeline for raw restaurant order data."""
    df_clean = df.copy()

    # 1. Remove duplicates
    df_clean = df_clean.drop_duplicates()

    # 2. Parse dates
    df_clean["date"] = pd.to_datetime(df_clean["date"], format="mixed")

    # 3. Handle missing values intelligently
    if df_clean["actual_selling_price"].isnull().any():
        df_clean["actual_selling_price"] = df_clean["actual_selling_price"].fillna(
            df_clean["actual_selling_price"].median()
        )
    if df_clean["weather_condition"].isnull().any():
        df_clean["weather_condition"] = df_clean["weather_condition"].fillna(
            df_clean["weather_condition"].mode()[0]
        )
    df_clean["quantity_sold"] = df_clean["quantity_sold"].fillna(0).astype(int)

    # 4. Convert booleans to int
    df_clean["has_promotion"] = df_clean["has_promotion"].astype(int)
    df_clean["special_event"] = df_clean["special_event"].astype(int)

    # 5. Derived financial columns
    df_clean["total_revenue"] = (
        df_clean["actual_selling_price"] * df_clean["quantity_sold"]
    ).round(2)
    df_clean["profit_margin_pct"] = np.where(
        df_clean["actual_selling_price"] > 0,
        (
            (df_clean["actual_selling_price"] - df_clean["typical_ingredient_cost"])
            / df_clean["actual_selling_price"]
            * 100
        ).round(2),
        0,
    )

    # 6. Sort chronologically
    df_clean = df_clean.sort_values(
        ["restaurant_id", "date", "meal_type"]
    ).reset_index(drop=True)

    return df_clean


def aggregate_demand(df_clean: pd.DataFrame) -> pd.DataFrame:
    """Aggregate individual order rows into demand per (restaurant, date, meal_type)."""
    demand = (
        df_clean.groupby(["restaurant_id", "restaurant_type", "date", "meal_type"])
        .agg(
            total_orders=("quantity_sold", "count"),
            total_quantity=("quantity_sold", "sum"),
            total_revenue=("total_revenue", "sum"),
            avg_price=("actual_selling_price", "mean"),
            avg_ingredient_cost=("typical_ingredient_cost", "mean"),
            has_promotion=("has_promotion", "max"),
            special_event=("special_event", "max"),
            weather_condition=(
                "weather_condition",
                lambda x: x.mode()[0] if not x.empty else "Sunny",
            ),
            unique_items=("menu_item_name", "nunique"),
        )
        .reset_index()
    )

    demand["total_revenue"] = demand["total_revenue"].round(2)
    demand["avg_price"] = demand["avg_price"].round(2)
    demand["avg_ingredient_cost"] = demand["avg_ingredient_cost"].round(2)

    demand = demand.sort_values(
        ["restaurant_id", "meal_type", "date"]
    ).reset_index(drop=True)

    return demand
