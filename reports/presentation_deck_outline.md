# Viva Presentation Deck — 10 Slides

## Slide 1: Title & Objective
* **Title**: Restaurant Demand Intelligence & Operations Optimization System
* **Author**: Sanman Kadam
* **Problem**: Restaurants suffer from understaffing, food waste, and stockouts due to unpredictable demand.
* **Objective**: Predict aggregate demand per restaurant/meal shift and convert forecasts into staffing, inventory, and operational action plans.

---

## Slide 2: End-to-End System Architecture
* `Raw CSV` → `Data Validation` → `Python ETL` → `SQLite DB` → `Feature Engineering` → `Naive Baselines` → `XGBoost` → `Walk-Forward Validation` → `SHAP Explainability` → `Staffing Engine` → `Recipe-Based Inventory` → `Streamlit App` → `Power BI Dashboard`

---

## Slide 3: Exploratory Data Analysis & Business Insights
* Dinner/Lunch drive 75%+ of revenue volume
* Promotions increase demand (quantified uplift %)
* Weekend premium identified and measured
* Weather conditions impact delivery demand patterns

---

## Slide 4: SQL Architecture & Business Queries
* Star Schema: `restaurants`, `menu_items`, `orders`, `daily_demand`
* 10 analytical queries (restaurant ranking, promotion uplift, weather impact, under/over-performers)
* 4 production views: `vw_daily_restaurant_summary`, `vw_mealtype_demand`, `vw_staffing_requirements`, `vw_restaurant_performance`

---

## Slide 5: Feature Engineering & Data Leakage Prevention
* 20 features: Calendar (DayOfWeek, Month, Quarter, Weekend) + Lag (1, 7, 14, 28) + Rolling (7, 14, 28) + Context (Promotion, Weather, Event)
* `shift(1)` on all lag/rolling computations prevents data leakage
* Chronological train/test split (not random)

---

## Slide 6: Model Comparison & Naive Baselines
| Model | MAE | R² |
|---|---|---|
| Naive (Yesterday) | 229.30 | -0.60 |
| Seasonal Naive | 235.17 | -0.63 |
| Random Forest | 150.37 | 0.35 |
| XGBoost | 152.54 | 0.33 |
* ML models significantly outperform naive baselines → complexity is justified

---

## Slide 7: Walk-Forward Validation & Prediction Intervals
* 5-fold expanding-window walk-forward validation
* Walk-Forward MAE: 150.16 (production-realistic estimate)
* 90% prediction intervals: [−293, +372]
* Staffing/inventory planned for upper bound → safety margin

---

## Slide 8: SHAP Explainability & Business Interpretation
* Top demand drivers: Rolling_7, Lag_1, Lag_7, meal_type, has_promotion
* **Business statement**: "Historical demand momentum, weekly cyclical patterns, and promotional activity are the strongest contributors to high-demand predictions."

---

## Slide 9: Operations Intelligence — Staffing & Inventory
* **Staffing Engine**: `ceil(Demand/50) + Demand Bonus + 10% Safety Buffer`
* **Recipe-Based Inventory**: 14 menu items mapped to per-ingredient requirements (kg)
* **What-If Analysis**: Compare promotion ON/OFF, weather, weekend scenarios
* **Prediction Intervals**: Risk-adjusted planning using forecast uncertainty

---

## Slide 10: Conclusion & Business Impact
* 10,000+ transactions → 8,945 aggregate demand slots → 20 ML features → 5 models compared
* System converts raw sales data into actionable staffing schedules and ingredient procurement lists
* 23 automated unit tests, GitHub Actions CI, reproducible pipeline
* Reduces food waste, optimizes staff scheduling, eliminates peak-hour stockouts
