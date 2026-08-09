"""
Feature Engineering Module — Time-Series Lag, Rolling, and Calendar Features
Restaurant Demand Intelligence & Operations Optimization System
Author: Sanman Kadam
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder


def create_datetime_features(df: pd.DataFrame) -> pd.DataFrame:
    """Extract comprehensive calendar features from the date column."""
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
) -> pd.DataFrame:
    """Create lag and rolling features per group with proper shift to avoid leakage."""
    if group_cols is None:
        group_cols = ["restaurant_id", "meal_type"]

    out = df.copy()

    # Lag features — each uses shift() so only past data is referenced
    for lag in [1, 7, 14, 28]:
        col_name = f"Lag_{lag}"
        out[col_name] = out.groupby(group_cols)[target].shift(lag)

    # Rolling features — shift(1) first, then rolling mean
    for window in [7, 14, 28]:
        col_name = f"Rolling_{window}"
        out[col_name] = out.groupby(group_cols)[target].transform(
            lambda x: x.shift(1).rolling(window, min_periods=1).mean()
        )

    # Fill NaN in lag/rolling columns with group median, then global median
    lag_roll_cols = [
        "Lag_1", "Lag_7", "Lag_14", "Lag_28",
        "Rolling_7", "Rolling_14", "Rolling_28",
    ]
    for col in lag_roll_cols:
        out[col] = out.groupby(group_cols)[col].transform(
            lambda x: x.fillna(x.median() if pd.notna(x.median()) else 0)
        )
        out[col] = out[col].fillna(out[target].median())

    return out


def encode_categoricals(df: pd.DataFrame):
    """Label-encode categorical columns and return encoders for inverse transform."""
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
    """Return the list of feature columns used for ML training."""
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
