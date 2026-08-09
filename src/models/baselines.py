"""
Baseline Forecasting Models — Naive & Seasonal Naive
Restaurant Demand Intelligence & Operations Optimization System
Author: Sanman Kadam
"""

import pandas as pd
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def naive_forecast(df: pd.DataFrame, target: str = "total_quantity") -> pd.Series:
    """Naive baseline: demand = yesterday's demand (Lag_1)."""
    return df["Lag_1"].copy()


def seasonal_naive_forecast(df: pd.DataFrame, target: str = "target") -> pd.Series:
    """Seasonal naive baseline: demand = same day last week (Lag_7)."""
    return df["Lag_7"].copy()


def evaluate_baseline(y_true, y_pred, name: str = "Baseline") -> dict:
    """Compute MAE, RMSE, R², WAPE, and Forecast Bias for a baseline model."""
    mask = y_pred.notna() & y_true.notna()
    y_t = y_true[mask]
    y_p = y_pred[mask]

    mae = mean_absolute_error(y_t, y_p)
    rmse = np.sqrt(mean_squared_error(y_t, y_p))
    r2 = r2_score(y_t, y_p)

    # WAPE = sum(|y - y_hat|) / sum(y) * 100
    total_y = y_t.sum()
    wape = (np.abs(y_t - y_p).sum() / total_y * 100) if total_y > 0 else np.nan

    # Forecast Bias = sum(y_hat - y) / sum(y) * 100
    bias = ((y_p - y_t).sum() / total_y * 100) if total_y > 0 else np.nan

    # MAPE
    nonzero = y_t > 0
    mape = (np.abs((y_t[nonzero] - y_p[nonzero]) / y_t[nonzero]) * 100).mean() if nonzero.sum() > 0 else np.nan

    return {
        "Model": name,
        "MAE": round(mae, 2),
        "RMSE": round(rmse, 2),
        "R2": round(r2, 4),
        "WAPE%": round(wape, 2) if pd.notna(wape) else None,
        "Bias%": round(bias, 2) if pd.notna(bias) else None,
        "MAPE%": round(mape, 2) if pd.notna(mape) else None,
    }
