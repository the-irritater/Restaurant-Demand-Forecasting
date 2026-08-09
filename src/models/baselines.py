"""
Baseline Forecasting Models — Naive & Seasonal Naive
Restaurant Demand Intelligence & Operations Optimization System
Author: Sanman Kadam
"""

import pandas as pd
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def naive_forecast(df: pd.DataFrame, target: str = "total_quantity") -> pd.Series:
    """Naive baseline: tomorrow's demand = yesterday's demand (Lag_1)."""
    return df["Lag_1"].copy()


def seasonal_naive_forecast(df: pd.DataFrame, target: str = "total_quantity") -> pd.Series:
    """Seasonal naive baseline: demand = same meal/day last week (Lag_7)."""
    return df["Lag_7"].copy()


def evaluate_baseline(y_true, y_pred, name: str = "Baseline") -> dict:
    """Evaluate a baseline model and return metrics dict."""
    mask = y_pred.notna() & y_true.notna()
    y_t = y_true[mask]
    y_p = y_pred[mask]

    mae = mean_absolute_error(y_t, y_p)
    rmse = np.sqrt(mean_squared_error(y_t, y_p))
    r2 = r2_score(y_t, y_p)

    # MAPE — guard against division by zero
    nonzero_mask = y_t > 0
    if nonzero_mask.sum() > 0:
        mape = (np.abs((y_t[nonzero_mask] - y_p[nonzero_mask]) / y_t[nonzero_mask]) * 100).mean()
    else:
        mape = np.nan

    return {
        "Model": name,
        "MAE": round(mae, 2),
        "RMSE": round(rmse, 2),
        "R2": round(r2, 4),
        "MAPE": round(mape, 2) if pd.notna(mape) else None,
    }
