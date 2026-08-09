"""
Model Training Module — ML Models, Walk-Forward Validation, Prediction Intervals
Restaurant Demand Intelligence & Operations Optimization System
Author: Sanman Kadam
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def get_models():
    """Return dict of model name → model instance."""
    return {
        "Linear Regression": LinearRegression(),
        "Random Forest": RandomForestRegressor(
            n_estimators=200, max_depth=14, min_samples_leaf=5, random_state=42, n_jobs=-1
        ),
        "XGBoost": XGBRegressor(
            n_estimators=400,
            learning_rate=0.03,
            max_depth=7,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=0.1,
            reg_lambda=1.0,
            random_state=42,
        ),
    }


def evaluate_model(y_true, y_pred, name: str = "Model") -> dict:
    """Compute MAE, RMSE, R², MAPE for a model."""
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)

    nonzero = y_true > 0
    if nonzero.sum() > 0:
        mape = (np.abs((y_true[nonzero] - y_pred[nonzero]) / y_true[nonzero]) * 100).mean()
    else:
        mape = np.nan

    return {
        "Model": name,
        "MAE": round(mae, 2),
        "RMSE": round(rmse, 2),
        "R2": round(r2, 4),
        "MAPE": round(mape, 2) if pd.notna(mape) else None,
    }


def walk_forward_validation(df, feature_cols, target_col, model_class_fn, n_splits=5):
    """
    Walk-forward expanding-window time-series validation.
    Returns aggregated metrics across folds and per-fold results.
    """
    dates = df["date"].sort_values().unique()
    total = len(dates)
    test_size = total // (n_splits + 1)

    fold_results = []
    all_y_true = []
    all_y_pred = []

    for fold in range(n_splits):
        train_end_idx = total - (n_splits - fold) * test_size
        test_end_idx = train_end_idx + test_size

        train_dates = dates[:train_end_idx]
        test_dates = dates[train_end_idx:test_end_idx]

        train_mask = df["date"].isin(train_dates)
        test_mask = df["date"].isin(test_dates)

        X_train = df.loc[train_mask, feature_cols]
        y_train = df.loc[train_mask, target_col]
        X_test = df.loc[test_mask, feature_cols]
        y_test = df.loc[test_mask, target_col]

        if len(X_test) == 0 or len(X_train) == 0:
            continue

        model = model_class_fn()
        model.fit(X_train, y_train)
        preds = model.predict(X_test)

        metrics = evaluate_model(y_test, preds, name=f"Fold {fold + 1}")
        fold_results.append(metrics)

        all_y_true.extend(y_test.tolist())
        all_y_pred.extend(preds.tolist())

    overall = evaluate_model(
        np.array(all_y_true), np.array(all_y_pred), name="Walk-Forward Aggregate"
    )

    return overall, fold_results


def compute_prediction_intervals(y_true, y_pred, confidence=0.90):
    """
    Compute prediction intervals based on residual distribution.
    Returns lower_bound, upper_bound arrays relative to predictions.
    """
    residuals = y_true - y_pred
    alpha = 1 - confidence
    lower_q = np.quantile(residuals, alpha / 2)
    upper_q = np.quantile(residuals, 1 - alpha / 2)
    return lower_q, upper_q


def forecast_accuracy_by_group(df, y_true_col, y_pred_col, group_col):
    """Calculate forecast accuracy (100 - MAPE) grouped by a column."""
    results = []
    for group_val, grp in df.groupby(group_col):
        y_t = grp[y_true_col]
        y_p = grp[y_pred_col]
        nonzero = y_t > 0
        if nonzero.sum() > 0:
            mape = (np.abs((y_t[nonzero] - y_p[nonzero]) / y_t[nonzero]) * 100).mean()
            accuracy = max(0, 100 - mape)
        else:
            mape = np.nan
            accuracy = np.nan
        results.append({
            group_col: group_val,
            "MAPE": round(mape, 2) if pd.notna(mape) else None,
            "Forecast_Accuracy_Pct": round(accuracy, 2) if pd.notna(accuracy) else None,
            "Sample_Size": len(grp),
        })
    return pd.DataFrame(results).sort_values("Forecast_Accuracy_Pct", ascending=False)
