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
| How much demand will each restaurant experience tomorrow? | CV-selected model demand forecast per slot |
| Which meal period will have the highest volume? | Meal-type accuracy breakdown (MAE, WAPE, Bias) |
| Which factors influence demand most strongly? | SHAP explainability analysis on winning model |
| How many staff members should be scheduled? | Demand-based staffing recommendation engine |
| How much inventory should be prepared? | Recipe-based ingredient requirements via dynamic menu mix |
| Which locations are consistently under or over-performing? | SQL performance classification views |
| How reliable are the forecasts? | Walk-forward validation and out-of-sample prediction intervals |
| What is the expected impact of promotional campaigns? | Scenario-based promotional demand simulation |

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
Chronological Train/Dev vs Holdout Test Split
      │
      ▼
Walk-Forward CV on Train/Dev (Model Selection: Random Forest)
      │
      ▼
Single Evaluation on Holdout Test & Out-of-Sample Calibration Intervals
      │
      ▼
SHAP Explainability (Random Forest)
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

## Model Benchmarking & CV Model Selection Results

Models were benchmarked across candidate architectures. Model selection was conducted **strictly on Train/Dev data using 5-fold Walk-Forward Cross-Validation**, leaving the holdout test set completely untouched until final evaluation.

### 5-Fold Walk-Forward CV Results (Train/Dev Data)

| Model | CV MAE | CV R² | CV WAPE (%) | CV Bias (%) |
| :--- | :---: | :---: | :---: | :---: |
| Linear Regression | 53.82 | 0.4471 | 105.57 | +4.70 |
| **Random Forest (Objective Winner)** | **49.15** | **0.5263** | **96.41** | **+8.32** |
| XGBoost Regressor | 50.01 | 0.5124 | 98.09 | +9.47 |

> **Objective Selection Decision**: Random Forest was objectively selected for deployment based on the lowest Walk-Forward CV MAE (49.15 vs XGBoost 50.01) and superior stability across validation folds.

### Final Holdout Test Evaluation (Evaluated ONCE on Holdout Data)

| Model | MAE | RMSE | R² | WAPE (%) | Bias (%) | MAPE (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Naive Baseline (Yesterday) | 94.54 | 222.24 | -0.9383 | 176.10 | -0.13 | 137.13 |
| Seasonal Naive (Last Week) | 93.30 | 220.60 | -0.9098 | 173.80 | -1.12 | 111.93 |
| Linear Regression | 71.89 | 164.86 | -0.0665 | 133.92 | -38.61 | 138.32 |
| **Random Forest (Selected Model)** | **52.15** | **115.23** | **0.4789** | **97.14** | **+8.14** | **121.11** |
| XGBoost Regressor | 53.02 | 120.03 | 0.4346 | 98.77 | +9.88 | 123.46 |

**Empirical Interval Coverage (90% Target)**: Empirical Holdout Coverage = **89.0%**, Average Width = **247.81 units** (`[-72.8, +175.0]`).

---

## Methodological Improvements & Anti-Leakage Verification

1. **Strictly Leakage-Free Model Selection**: Model selection is performed strictly on 5-fold Walk-Forward CV evaluated on Train/Dev data. The final test set is touched only once for final metric reporting.
2. **Zero Temporal Feature Leakage**: Constructed a complete calendar grid indexed by `(restaurant_id, meal_type, date)`. Initial 28-day lag warmup periods are dropped via `dropna()` rather than filled with full-series medians. Verified by automated pytest unit test `test_zero_data_leakage`.
3. **Calendar-Aware Lags**: Lags strictly represent $t-1$, $t-7$, $t-14$, and $t-28$ calendar days rather than row-position shifts.
4. **Out-of-Sample Calibration Prediction Intervals**: Uncertainty bounds `[-72.8, +175.0]` derived from out-of-sample calibration residuals collected across validation folds, achieving **89.0% empirical coverage**.
5. **LabelEncoder Synchronization**: Streamlit application uses saved `label_encoders.pkl` transformer objects, preventing categorical encoding prediction bugs.
6. **Dynamic Menu Mix Inventory**: Recipe engine dynamically calculates sales proportion mix from historical orders rather than relying on static global assumptions.
7. **Single Source of Truth**: All operational, database export, and web application logic calls centralized pipeline modules, eliminating inconsistent code paths.

---

## Technical Stack Summary

- **Language**: Python 3.10
- **Database**: SQLite (DDL with UNIQUE & CHECK constraints, 4 Tables, 4 Views, 10 Analytical Queries)
- **Machine Learning**: Scikit-Learn, XGBoost, SHAP
- **Testing**: pytest (24 passing unit tests including anti-leakage test)
- **CI/CD**: GitHub Actions
- **Web Application**: Streamlit (7 Modules)
- **Business Intelligence**: Power BI
