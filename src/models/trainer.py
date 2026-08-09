"""
Model Training Module — Statistically Rigorous CV-Based Model Selection & Conformal Intervals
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
    """Return dictionary of models for benchmarking."""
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
    """
    Compute comprehensive forecasting metrics:
    - MAE: Mean Absolute Error
    - RMSE: Root Mean Squared Error
    - R²: Coefficient of Determination
    - WAPE%: Weighted Absolute Percentage Error = sum(|y - y_hat|) / sum(y) * 100
    - Bias%: Forecast Bias = sum(y_hat - y) / sum(y) * 100
    - MAPE%: Mean Absolute Percentage Error
    """
    y_t = np.array(y_true)
    y_p = np.array(y_pred)

    mae = mean_absolute_error(y_t, y_p)
    rmse = np.sqrt(mean_squared_error(y_t, y_p))
    r2 = r2_score(y_t, y_p)

    total_y = np.sum(y_t)
    wape = (np.sum(np.abs(y_t - y_p)) / total_y * 100) if total_y > 0 else np.nan
    bias = (np.sum(y_p - y_t) / total_y * 100) if total_y > 0 else np.nan

    nonzero = y_t > 0
    mape = (np.mean(np.abs((y_t[nonzero] - y_p[nonzero]) / y_t[nonzero])) * 100) if np.sum(nonzero) > 0 else np.nan

    return {
        "Model": name,
        "MAE": round(float(mae), 2),
        "RMSE": round(float(rmse), 2),
        "R2": round(float(r2), 4),
        "WAPE%": round(float(wape), 2) if pd.notna(wape) else None,
        "Bias%": round(float(bias), 2) if pd.notna(bias) else None,
        "MAPE%": round(float(mape), 2) if pd.notna(mape) else None,
    }


def walk_forward_validation(df, feature_cols, target_col, model_factory_fn, n_splits=5):
    """
    Walk-forward expanding-window time-series validation.
    Evaluates models strictly on sequential expanding validation folds.
    Returns overall aggregate metrics, per-fold results, and calibration residuals.
    """
    dates = df["date"].sort_values().unique()
    total = len(dates)
    test_size = total // (n_splits + 1)

    fold_results = []
    all_y_true = []
    all_y_pred = []
    calibration_residuals = []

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

        model = model_factory_fn()
        model.fit(X_train, y_train)
        preds = model.predict(X_test)

        residuals = y_test.values - preds
        calibration_residuals.extend(residuals.tolist())

        metrics = evaluate_model(y_test, preds, name=f"Fold {fold + 1}")
        fold_results.append(metrics)

        all_y_true.extend(y_test.tolist())
        all_y_pred.extend(preds.tolist())

    overall = evaluate_model(
        np.array(all_y_true), np.array(all_y_pred), name="Walk-Forward Aggregate"
    )

    return overall, fold_results, np.array(calibration_residuals)


def select_best_model_from_cv(cv_results_dict):
    """
    STRICTLY LEAKAGE-FREE MODEL SELECTION:
    Receives walk-forward CV aggregate metrics evaluated on Train/Dev data.
    Selects winning model based on lowest Walk-Forward CV MAE and WAPE.
    The test set is NEVER used for model selection.
    """
    best_name = min(
        cv_results_dict,
        key=lambda m: (cv_results_dict[m]["MAE"], cv_results_dict[m]["WAPE%"])
    )
    best_cv_mae = cv_results_dict[best_name]["MAE"]
    return best_name, best_cv_mae


def compute_prediction_intervals(calibration_residuals, confidence=0.90):
    """
    Compute residual quantile offsets using out-of-sample calibration residuals.
    Returns lower_offset, upper_offset.
    """
    alpha = 1.0 - confidence
    lower_q = np.quantile(calibration_residuals, alpha / 2.0)
    upper_q = np.quantile(calibration_residuals, 1.0 - alpha / 2.0)
    return float(lower_q), float(upper_q)


def evaluate_conformal_coverage(y_true, y_pred, lower_offset, upper_offset):
    """
    Evaluate empirical prediction interval coverage % and average interval width on holdout data.
    """
    yt = np.array(y_true)
    yp = np.array(y_pred)

    lower_bounds = yp + lower_offset
    upper_bounds = yp + upper_offset

    covered = (yt >= lower_bounds) & (yt <= upper_bounds)
    coverage_pct = float(np.mean(covered) * 100.0)
    avg_width = float(np.mean(upper_bounds - lower_bounds))

    return {
        "target_coverage_pct": 90.0,
        "empirical_coverage_pct": round(coverage_pct, 2),
        "average_interval_width": round(avg_width, 2)
    }


def forecast_accuracy_by_group(df, y_true_col, y_pred_col, group_col):
    """Calculate forecast MAE, WAPE, and Bias grouped by a column."""
    results = []
    for group_val, grp in df.groupby(group_col):
        y_t = grp[y_true_col].values
        y_p = grp[y_pred_col].values
        metrics = evaluate_model(y_t, y_p, name=str(group_val))
        results.append({
            group_col: group_val,
            "MAE": metrics["MAE"],
            "WAPE%": metrics["WAPE%"],
            "Bias%": metrics["Bias%"],
            "Sample_Size": len(grp),
        })
    return pd.DataFrame(results).sort_values("WAPE%", ascending=True)
