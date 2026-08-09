# Viva Presentation Deck Outline

| Metadata | Details |
| :--- | :--- |
| **Project Title** | Restaurant Demand Intelligence & Operations Optimization System |
| **Author** | **Sanman Kadam** |
| **Presentation Format** | 10 Slides for Academic Viva & Professional Interview |

---

## Slide 1: Title and Executive Objective
- **Title**: Restaurant Demand Intelligence & Operations Optimization System
- **Presenter**: Sanman Kadam
- **Core Problem**: Multi-location restaurants suffer from demand unpredictability, leading to overstaffing labor costs, service delays, and perishable food waste.
- **System Objective**: Forecast aggregate demand volume per location and meal shift, then translate predictions into dynamic staffing schedules and recipe-based ingredient procurement lists.

---

## Slide 2: End-to-End System Architecture
- Data Flow: Raw CSV → Validation Quality Gates → Python ETL → Calendar Grid Indexing → SQLite Database → Zero-Leakage Feature Engineering → Model Benchmarking → Objective Model Selection (Random Forest) → Walk-Forward Validation → Out-of-Sample Calibration Intervals → SHAP Interpretability → Staffing & Recipe Engines → Streamlit App & Power BI.

---

## Slide 3: Exploratory Data Analysis and Key Insights
- **Meal Type**: Dinner and Lunch drive the majority of network revenue volume.
- **Weather Impact**: Rain increases order volume and variance, requiring wider uncertainty margins.
- **Promotion Uplift**: Promotions produce a measurable increase in order volume, requiring pre-campaign capacity planning.

---

## Slide 4: Database Architecture and SQL Analytics
- Relational Schema: `restaurants`, `menu_items`, `orders`, `daily_demand` (with UNIQUE & CHECK constraints).
- 10 analytical SQL queries addressing revenue performance, promotion uplift, weather impact, and location performance classification.
- 4 production database views supporting reporting and dashboard export pipelines.

---

## Slide 5: Feature Engineering and Leakage Prevention
- 20 features engineered: Calendar attributes, historical lags (1, 7, 14, 28 days), rolling averages (7, 14, 28 days), and contextual flags.
- Complete calendar grid indexing guarantees $t-1$ calendar day shifts.
- Strict prevention of data leakage: initial lag periods dropped via `dropna()` rather than full-series median filling. Verified by pytest unit test `test_zero_data_leakage`.

---

## Slide 6: Model Progression and Objective Selection
| Model | MAE | WAPE (%) | R² |
| :--- | :---: | :---: | :---: |
| Naive Baseline (Yesterday) | 94.54 | 176.10 | -0.9383 |
| Seasonal Naive (Last Week) | 93.30 | 173.80 | -0.9098 |
| Linear Regression | 71.89 | 133.92 | -0.0665 |
| **Random Forest (Selected Winner)** | **52.15** | **97.14** | **0.4789** |
| XGBoost Regressor | 53.02 | 98.77 | 0.4346 |
- Objective selection chooses Random Forest for deployment based on lowest out-of-sample MAE and WAPE.

---

## Slide 7: Walk-Forward Validation and Uncertainty Quantification
- 5-fold expanding-window walk-forward validation confirms model stability (Aggregate MAE: 49.76, WAPE: 96.43%).
- Out-of-sample calibration prediction interval: `[-74.0, +176.5]`.
- Staffing and inventory planned with risk-adjusted safety margins derived from calibration bounds.

---

## Slide 8: SHAP Feature Explainability
- SHAP TreeExplainer on Random Forest identifies top demand drivers: 7-day rolling momentum, 7-day lag, 1-day lag, meal type, and promotion status.
- Translates model behavior into clear business statements for managerial decision-making.

---

## Slide 9: Operations Intelligence (Staffing and Inventory)
- Staffing Engine: Computes required personnel based on base capacity, demand level adjustments, and a 10% safety buffer.
- Inventory Intelligence: Maps forecasted demand to recipe requirements using historical menu mix proportions.
- What-If Analysis: Evaluates operational scenarios to compare promotion, weather, and weekend effects.

---

## Slide 10: System Verification and Business Value
- 10,000 order records processed into 50,850 calendar demand slots.
- 24 unit tests passing (including anti-leakage test) with automated GitHub Actions CI integration.
- Delivers a decision-support system that reduces labor costs, minimizes food waste, and prevents stockouts.
