"""
Feature Engineering Module — Calendar Grid & Leakage-Free Time-Series Features
Restaurant Demand Intelligence & Operations Optimization System
Author: Sanman Kadam
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder


def create_calendar_grid(df_demand: pd.DataFrame) -> pd.DataFrame:
    """
    Construct a complete calendar grid for every (restaurant_id, meal_type, date) combination.
    Guarantees that shift(1) corresponds strictly to t-1 calendar day.
    """
    df = df_demand.copy()
    df["date"] = pd.to_datetime(df["date"])

    min_date = df["date"].min()
    max_date = df["date"].max()

    restaurants = df[["restaurant_id", "restaurant_type"]].drop_duplicates()
    meal_types = df["meal_type"].unique()
    all_dates = pd.date_range(min_date, max_date, freq="D")

    # Build full grid
    grid_list = []
    for _, rest_row in restaurants.iterrows():
        rid = rest_row["restaurant_id"]
        rtype = rest_row["restaurant_type"]
        for meal in meal_types:
            grid_list.append(pd.DataFrame({
                "date": all_dates,
                "restaurant_id": rid,
                "restaurant_type": rtype,
                "meal_type": meal,
            }))

    grid = pd.concat(grid_list, ignore_index=True)

    # Merge actual demand data onto full calendar grid
    merged = grid.merge(
        df,
        on=["date", "restaurant_id", "restaurant_type", "meal_type"],
        how="left"
    )

    # Fill unobserved dates with zero demand
    merged["total_quantity"] = merged["total_quantity"].fillna(0)
    merged["total_orders"] = merged["total_orders"].fillna(0)
    merged["total_revenue"] = merged["total_revenue"].fillna(0.0)
    merged["avg_price"] = merged["avg_price"].fillna(0.0)
    merged["has_promotion"] = merged["has_promotion"].fillna(0).astype(int)
    merged["special_event"] = merged["special_event"].fillna(0).astype(int)
    merged["weather_condition"] = merged["weather_condition"].fillna("Sunny")

    merged = merged.sort_values(["restaurant_id", "meal_type", "date"]).reset_index(drop=True)
    return merged


def create_datetime_features(df: pd.DataFrame) -> pd.DataFrame:
    """Extract calendar features from date column."""
    out = df.copy()
    out["day_of_week"] = out["date"].dt.dayofweek
    out["day_of_month"] = out["date"].dt.day
    out["week_of_year"] = out["date"].dt.isocalendar().week.astype(int)
    out["month"] = out["date"].dt.month
    out["quarter"] = out["date"].dt.quarter
    out["year"] = out["date"].dt.year
    out["is_weekend"] = (out["day_of_week"] >= 5).astype(int)
    out["is_month_start"] = out["date"].dt.is_month_start.astype(int)
    out["is_month_end"] = out["date"].dt.is_month_end.astype(int)
    return out


def create_lag_features(
    df: pd.DataFrame,
    target: str = "total_quantity",
    group_cols: list = None,
    drop_initial_lags: bool = True,
) -> pd.DataFrame:
    """
    Create calendar-aware lag and rolling features.
    
    Zero Leakage Guarantee:
    - shift(1) is applied first for rolling calculations.
    - NaNs resulting from initial lag periods (e.g. first 28 days) are NOT imputed with
      future or full-series medians. They are either dropped or filtered out.
    """
    if group_cols is None:
        group_cols = ["restaurant_id", "meal_type"]

    out = df.copy()

    # Create lag features
    for lag in [1, 7, 14, 28]:
        col_name = f"Lag_{lag}"
        out[col_name] = out.groupby(group_cols)[target].shift(lag)

    # Create rolling features (shift first, then rolling window)
    for window in [7, 14, 28]:
        col_name = f"Rolling_{window}"
        out[col_name] = out.groupby(group_cols)[target].transform(
            lambda x: x.shift(1).rolling(window, min_periods=window).mean()
        )

    lag_roll_cols = [
        "Lag_1", "Lag_7", "Lag_14", "Lag_28",
        "Rolling_7", "Rolling_14", "Rolling_28",
    ]

    if drop_initial_lags:
        # Drop rows where lag features are missing (initial 28 days per series)
        out = out.dropna(subset=lag_roll_cols).reset_index(drop=True)

    return out


def encode_categoricals(df: pd.DataFrame):
    """Label-encode categorical columns and return encoder objects."""
    out = df.copy()
    encoders = {}

    for col, encoded_name in [
        ("meal_type", "meal_type_encoded"),
        ("weather_condition", "weather_encoded"),
        ("restaurant_type", "restaurant_type_encoded"),
    ]:
        le = LabelEncoder()
        out[encoded_name] = le.fit_transform(out[col].astype(str))
        encoders[col] = le

    return out, encoders


def get_feature_columns():
    """Return feature column names used for training."""
    return [
        "restaurant_type_encoded",
        "meal_type_encoded",
        "weather_encoded",
        "has_promotion",
        "special_event",
        "day_of_week",
        "day_of_month",
        "week_of_year",
        "month",
        "quarter",
        "is_weekend",
        "is_month_start",
        "is_month_end",
        "Lag_1",
        "Lag_7",
        "Lag_14",
        "Lag_28",
        "Rolling_7",
        "Rolling_14",
        "Rolling_28",
    ]


def get_target_column():
    return "total_quantity"
