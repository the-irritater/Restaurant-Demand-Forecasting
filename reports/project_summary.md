# Project Technical Summary

| Metadata | Details |
| :--- | :--- |
| **Project Title** | Restaurant Demand Intelligence & Operations Optimization System |
| **Author** | **Sanman Kadam** |
| **Target Role** | Data Analyst / Data Scientist / Business Intelligence Analyst |
| **Selected Deployment Model** | **Random Forest Regressor** (Objective Winner: MAE 52.15, R² 0.4789, WAPE 97.14%) |

## Executive Summary

The Restaurant Demand Intelligence & Operations Optimization System addresses operational inefficiencies in multi-location restaurant management caused by demand volatility. By moving beyond simple sales forecasting, the system predicts aggregate demand volume per location and meal shift, then converts predictions into actionable recommendations for staffing schedules and recipe-based ingredient procurement requirements.

## Methodological Highlights

- **Complete Calendar Grid Indexing**: Full calendar grid per `(restaurant_id, meal_type, date)` ensuring `shift(1)` strictly equals $t-1$ calendar day.
- **Zero Temporal Leakage**: Dropped initial unobserved lag warmup periods (`dropna()`) without full-series median imputation. Verified by unit test `test_zero_data_leakage`.
- **Objective Model Selection**: Automated selection of the top-performing model based on out-of-sample MAE and WAPE.
- **WAPE & Bias Evaluation**: Evaluated using Weighted Absolute Percentage Error (WAPE) and Forecast Bias alongside MAE, RMSE, and R².
- **Calibration Prediction Intervals**: 90% uncertainty bounds `[-74.0, +176.5]` computed from walk-forward validation residuals.
- **LabelEncoder Synchronization**: Saved transformer objects prevent categorical encoding mismatch bugs in production UI.

## Model Benchmarking Results

| Model | MAE | RMSE | R² | WAPE (%) | Bias (%) | MAPE (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Naive Baseline (Yesterday) | 94.54 | 222.24 | -0.9383 | 176.10 | -0.13 | 137.13 |
| Seasonal Naive (Last Week) | 93.30 | 220.60 | -0.9098 | 173.80 | -1.12 | 111.93 |
| Linear Regression | 71.89 | 164.86 | -0.0665 | 133.92 | -38.61 | 138.32 |
| **Random Forest (Selected Winner)** | **52.15** | **115.23** | **0.4789** | **97.14** | **8.14** | **121.11** |
| XGBoost Regressor | 53.02 | 120.03 | 0.4346 | 98.77 | 9.88 | 123.46 |

**Walk-Forward Validation (Random Forest, 5 Folds)**: Aggregate MAE = 49.76, R² = 0.5129, WAPE = 96.43%, Bias = 7.59%

## Quantified System Metrics

- Processed 10,000 order transactions across 50 restaurant locations into 50,850 calendar demand slots.
- Engineered 20 leakage-free features with explicit verification against temporal data leakage.
- Demonstrated predictive superior performance of Random Forest over naive baselines and linear regression.
- Implemented 24 passing unit tests and automated GitHub Actions CI validation.
