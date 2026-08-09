# Project Technical Summary

| Metadata | Details |
| :--- | :--- |
| **Project Title** | Restaurant Demand Intelligence & Operations Optimization System |
| **Author** | **Sanman Kadam** |
| **Target Role** | Data Analyst / Data Scientist / Business Intelligence Analyst |
| **Core Architecture** | Data Validation → ETL → SQL DB → Feature Engineering → XGBoost → SHAP → Operations |

## Executive Summary

The Restaurant Demand Intelligence & Operations Optimization System addresses operational inefficiencies in multi-location restaurant management caused by demand volatility. By moving beyond simple sales forecasting, the system predicts aggregate demand volume per location and meal shift, then converts predictions into actionable recommendations for staffing schedules and recipe-based ingredient procurement requirements.

## Technical Architecture

| Component | Implementation Details |
| :--- | :--- |
| **Data Validation** | Quality gates checking duplicates, nulls, price thresholds, and row counts |
| **Data Pipeline** | Python (Pandas, NumPy, SQLAlchemy) structured across raw, cleaned, processed, and feature layers |
| **Database** | SQLite schema (`database/restaurant_demand.db`) with 4 tables, 4 views, and 10 analytical SQL queries |
| **Feature Engineering** | 20 features including calendar attributes, historical lags (1, 7, 14, 28 days), and rolling averages (7, 14, 28 days) |
| **Model Progression** | Naive baselines → Linear Regression → Random Forest → XGBoost Regressor |
| **Validation** | 5-fold expanding-window walk-forward validation and 90% prediction intervals |
| **Explainability** | SHAP TreeExplainer feature importance and directional summary analysis |
| **Decision Engines** | Staffing recommendation engine (with demand-level adjustments and safety buffers) and recipe-based ingredient procurement mapping |
| **Application Layer** | Streamlit interactive web application with 7 modules including What-If scenario analysis |
| **BI Integration** | Power BI specification guide and clean data exports |

## Model Performance Benchmarks

| Model | MAE | RMSE | R² | MAPE (%) |
| :--- | :---: | :---: | :---: | :---: |
| Naive Baseline (Yesterday) | 229.30 | 330.10 | -0.5964 | 201.42 |
| Seasonal Naive (Last Week) | 235.17 | 333.37 | -0.6283 | 155.99 |
| Linear Regression | 274.21 | 764.96 | -7.5732 | 197.50 |
| Random Forest | 150.37 | 209.97 | 0.3541 | 137.06 |
| XGBoost Regressor | 152.54 | 213.38 | 0.3329 | 143.10 |

**Walk-Forward Validation (XGBoost, 5 Folds)**: Aggregate MAE = 150.16, R² = 0.3293

## Operational Decision Support Logic

### 1. Demand Categorization
- **LOW**: < 200 units
- **MEDIUM**: 200 - 400 units
- **HIGH**: 400 - 700 units
- **VERY HIGH**: >= 700 units

### 2. Staffing Formula
Base Staffing = ceil(Predicted Demand / Staff Capacity)
Total Staff = Base Staffing + Demand Level Bonus + Safety Buffer (10%)

### 3. Inventory Procurement Formula
Required Purchase Quantity = Required Recipe Inventory + Safety Stock (10%) - Current Stock

## Quantified Business Impact

- Processed 10,000 order transactions across 50 restaurant locations.
- Engineered 20 features with strict control against temporal data leakage.
- Demonstrated predictive value of ML models over naive baselines.
- Quantified promotion uplift and weather impacts via What-If scenario simulations.
- Implemented 23 passing unit tests and automated GitHub Actions CI validation.
