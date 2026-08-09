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
- Data Flow: Raw CSV → Validation Quality Gates → Python ETL → SQLite Database → Feature Engineering → Naive Baselines → Machine Learning → Walk-Forward Validation → SHAP Interpretability → Operations Engines → Streamlit & Power BI.

---

## Slide 3: Exploratory Data Analysis and Key Insights
- **Meal Type**: Dinner and Lunch drive the majority of network revenue volume.
- **Weather Impact**: Rain increases order volume and variance, requiring wider uncertainty margins.
- **Promotion Uplift**: Promotions produce a measurable increase in order volume, requiring pre-campaign capacity planning.

---

## Slide 4: Database Architecture and SQL Analytics
- Relational Schema: `restaurants`, `menu_items`, `orders`, `daily_demand`.
- 10 analytical SQL queries addressing revenue performance, promotion uplift, weather impact, and location performance classification.
- 4 production database views supporting reporting and dashboard export pipelines.

---

## Slide 5: Feature Engineering and Leakage Prevention
- 20 features engineered: Calendar attributes, historical lags (1, 7, 14, 28 days), rolling averages (7, 14, 28 days), and contextual flags.
- Strict prevention of data leakage through explicit shift transformations (`shift(1)`) on all lag and rolling calculations.
- Chronological train-test splitting rather than random splits.

---

## Slide 6: Model Progression and Baseline Evaluation
- Models evaluated: Naive Baseline (Yesterday), Seasonal Naive (Last Week), Linear Regression, Random Forest, XGBoost Regressor.
- Results demonstrate that tree ensemble models significantly outperform naive baselines, confirming the predictive value of engineered features.

---

## Slide 7: Walk-Forward Validation and Uncertainty Quantification
- 5-fold expanding-window walk-forward validation provides production-realistic accuracy estimates.
- 90% prediction intervals quantify forecast uncertainty, allowing risk-adjusted scheduling for peak demand scenarios.

---

## Slide 8: SHAP Feature Explainability
- SHAP TreeExplainer identifies top demand drivers: 7-day rolling momentum, 7-day lag, 1-day lag, meal type, and promotion status.
- Translates model behavior into clear business statements for managerial decision-making.

---

## Slide 9: Operations Intelligence (Staffing and Inventory)
- Staffing Engine: Computes required personnel based on demand level adjustments and a 10% safety buffer.
- Inventory Intelligence: Maps forecasted demand to recipe requirements for 14 menu items, outputting ingredient procurement lists in kilograms.
- What-If Analysis: Evaluates operational scenarios to compare promotion, weather, and weekend effects.

---

## Slide 10: System Verification and Business Value
- 10,000 order records processed, 8,945 demand slots modeled.
- 23 unit tests passing with automated GitHub Actions CI integration.
- Delivers a decision-support system that reduces labor costs, minimizes food waste, and prevents stockouts.
