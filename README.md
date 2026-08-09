# Restaurant Demand Intelligence & Operations Optimization System

| Metadata | Details |
| :--- | :--- |
| **Author** | **Sanman Kadam** |
| **Role Target** | Data Analyst / Data Scientist / Operations Research Analyst |
| **Technologies** | Python, SQL, Random Forest, XGBoost, SHAP, Streamlit, Power BI |
| **Dataset** | Multi-Location Restaurant Transactions (10,000 records across 50 locations) |
| **Repository** | Restaurant-Demand-Forecasting |

An end-to-end demand intelligence and operations optimization system for multi-location restaurants. This system goes beyond basic sales forecasting by predicting aggregate demand per restaurant location and meal shift, then translating predictions into actionable recommendations for shift staffing levels, recipe-based ingredient procurement, and operational risk management.

---

## Business Problem & Operational Objectives

Restaurant management faces significant operational challenges due to demand variance. Inaccurate forecasting causes:
- **Understaffing**: Service delays, lower customer satisfaction, and lost revenue during peak demand.
- **Overstaffing**: Excess labor expenditure during low-volume shifts.
- **Inventory Waste and Stockouts**: Over-purchasing perishable items or depleting key ingredients prematurely.

### Core System Capabilities

| Business Question | System Output |
| :--- | :--- |
| How much demand will each restaurant experience tomorrow? | Objectively selected model demand forecast per slot |
| Which meal period will have the highest volume? | Meal-type accuracy breakdown (MAE, WAPE, Bias) |
| Which factors influence demand most strongly? | SHAP explainability analysis on winning model |
| How many staff members should be scheduled? | Staffing recommendation engine with safety buffers |
| How much inventory should be prepared? | Recipe-based ingredient requirements via historical menu mix |
| Which locations are consistently under or over-performing? | SQL performance classification views |
| How reliable are the forecasts? | Walk-forward validation and out-of-sample calibration intervals |
| What is the expected impact of promotional campaigns? | What-If scenario simulation |

---

## System Architecture

```text
Raw Data (CSV)
      │
      ▼
Data Validation (Quality Gates)
      │
      ▼
Data Cleaning & Transformation
      │
      ▼
Calendar Grid Indexing (per location/date/meal)
      │
      ▼
SQLite Relational Database (Constraints & Views)
      │
      ▼
Zero-Leakage Feature Engineering (Calendar, Lag, Rolling)
      │
      ▼
Baseline Models → Linear Regression → Random Forest → XGBoost
      │
      ▼
Objective Model Selection & 5-Fold Walk-Forward Validation
      │
      ▼
Out-of-Sample Conformal/Calibration Prediction Intervals
      │
      ▼
SHAP Explainability
      │
  ┌───┴───┐
  ▼       ▼
Staffing  Inventory
Engine    Intelligence
  │       │
  ▼       ▼
Power BI  Streamlit Application
Dashboard (LabelEncoder Synced)
```

---

## Model Benchmarking & Objective Selection Results

Evaluated using chronological train-test splits and 5-fold expanding-window walk-forward validation. Naive baselines included to verify predictive gain.

| Model | MAE | RMSE | R² | WAPE (%) | Bias (%) | MAPE (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Naive Baseline (Yesterday) | 94.54 | 222.24 | -0.9383 | 176.10 | -0.13 | 137.13 |
| Seasonal Naive (Last Week) | 93.30 | 220.60 | -0.9098 | 173.80 | -1.12 | 111.93 |
| Linear Regression | 71.89 | 164.86 | -0.0665 | 133.92 | -38.61 | 138.32 |
| **Random Forest (Objective Winner)** | **52.15** | **115.23** | **0.4789** | **97.14** | **8.14** | **121.11** |
| XGBoost Regressor | 53.02 | 120.03 | 0.4346 | 98.77 | 9.88 | 123.46 |

**Walk-Forward Validation (Random Forest, 5 Folds)**: Aggregate MAE = 49.76, R² = 0.5129, WAPE = 96.43%, Bias = 7.59%

> **Objective Selection Decision**: Random Forest was automatically selected as the deployment model based on lowest out-of-sample MAE (52.15 vs XGBoost 53.02) and superior walk-forward stability across validation folds.

---

## Methodological Improvements & Anti-Leakage Verification

1. **Zero Data Leakage**: Constructed a complete calendar grid indexed by `(restaurant_id, meal_type, date)`. Initial 28-day lag warmup periods are dropped via `dropna()` rather than filled with full-series medians, ensuring no future information enters past training data. Verified by automated pytest unit test `test_zero_data_leakage`.
2. **Calendar-Aware Lags**: Lags strictly represent $t-1$, $t-7$, $t-14$, and $t-28$ calendar days rather than row-position shifts.
3. **Objective Model Selection**: Deploys the model with the lowest validation MAE/WAPE dynamically rather than hardcoding.
4. **Out-of-Sample Prediction Intervals**: Uncertainty bounds `[-74.0, +176.5]` derived from out-of-sample calibration residuals collected across validation folds.
5. **LabelEncoder Synchronization**: Streamlit application uses saved `label_encoders.pkl` transformer objects, preventing categorical encoding prediction bugs.
6. **Proportional Menu Mix Inventory**: Recipe engine maps total demand using historical menu proportions rather than equal item division.
7. **Out-of-Sample Power BI Metrics**: `fact_demand_forecast.csv` explicitly flags `split_type` (`TRAIN` vs `TEST`), evaluating error metrics strictly out-of-sample.

---

## Technical Stack Summary

- **Language**: Python 3.10
- **Database**: SQLite (DDL with UNIQUE & CHECK constraints, 4 Tables, 4 Views, 10 Analytical Queries)
- **Machine Learning**: Scikit-Learn, XGBoost, SHAP
- **Testing**: pytest (24 passing unit tests including anti-leakage test)
- **CI/CD**: GitHub Actions
- **Web Application**: Streamlit (7 Modules)
- **Business Intelligence**: Power BI
