# Restaurant Demand Intelligence & Operations Optimization System

| Metadata | Details |
| :--- | :--- |
| **Author** | **Sanman Kadam** |
| **Role Target** | Data Analyst / Data Scientist / Operations Research Analyst |
| **Technologies** | Python, SQL, XGBoost, Random Forest, SHAP, Streamlit, Power BI |
| **Dataset** | Restaurant Order Transactions (10,000 records across 50 locations) |
| **Repository** | Restaurant-Demand-Forecasting |

An end-to-end demand intelligence and operations optimization system for multi-location restaurants. This system goes beyond basic sales forecasting by predicting aggregate demand per restaurant location and meal shift, then translating predictions into actionable recommendations for staffing levels, recipe-based ingredient procurement, and operational risk management.

---

## Business Problem & Operational Objectives

Restaurant management faces significant operational challenges due to demand variance. Inaccurate forecasting causes:
- **Understaffing**: Service delays, lower customer satisfaction, and lost revenue during peak demand.
- **Overstaffing**: Excess labor expenditure during low-volume shifts.
- **Inventory Waste and Stockouts**: Over-purchasing perishable items or depleting key ingredients prematurely.

### Core System Capabilities

| Business Question | System Output |
| :--- | :--- |
| How much demand will each restaurant experience tomorrow? | XGBoost demand forecast per slot |
| Which meal period will have the highest volume? | Meal-type accuracy breakdown |
| Which factors influence demand most strongly? | SHAP explainability analysis |
| How many staff members should be scheduled? | Staffing recommendation engine with safety buffers |
| How much inventory should be prepared? | Recipe-based ingredient requirement calculations |
| Which locations are consistently under or over-performing? | SQL performance classification views |
| How reliable are the forecasts? | Walk-forward validation and 90% prediction intervals |
| What is the expected impact of promotional campaigns? | What-If scenario analysis |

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
Demand Aggregation (per location/date/meal)
      │
      ▼
SQLite Relational Database
      │
      ▼
Feature Engineering (Calendar, Lag, Rolling)
      │
      ▼
Baseline Models → Linear Regression → Random Forest → XGBoost
      │
      ▼
Walk-Forward Validation & Prediction Intervals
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
Dashboard (What-If Analysis)
```

---

## Project Structure

```text
restaurant-demand-intelligence/
├── data/
│   ├── raw/restaurant_sales_data.csv
│   ├── cleaned/orders_cleaned.csv
│   ├── processed/demand_aggregated.csv
│   └── features/demand_features.csv
├── notebooks/
│   ├── Complete_Analysis.ipynb
│   └── plots/
├── src/
│   ├── data/validator.py, cleaner.py
│   ├── features/engineer.py
│   ├── models/baselines.py, trainer.py
│   ├── operations/staffing.py, inventory.py
│   ├── database/manager.py
│   ├── pipeline.py
│   └── generate_notebook.py
├── sql/
│   ├── create_tables.sql
│   ├── analysis.sql
│   └── views.sql
├── database/restaurant_demand.db
├── models/
├── dashboard/
│   ├── power_bi_data_exports/
│   └── power_bi_guide.md
├── app/app.py
├── tests/
│   ├── test_cleaning.py
│   ├── test_features.py
│   └── test_operations.py
├── reports/
│   ├── data_quality_report.json
│   ├── model_comparison.csv
│   ├── walk_forward_results.csv
│   ├── accuracy_by_restaurant.csv
│   ├── accuracy_by_meal.csv
│   ├── project_summary.md
│   └── presentation_deck_outline.md
├── .github/workflows/ci.yml
├── requirements.txt
├── .gitignore
└── README.md
```

---

## Execution Guide

### 1. Installation
```bash
pip install -r requirements.txt
```

### 2. Pipeline Execution
```bash
python src/pipeline.py
```

### 3. Unit Verification
```bash
python -m pytest tests/ -v
```

### 4. Interactive Web Application
```bash
streamlit run app/app.py
```

---

## Model Evaluation & Performance Summary

Evaluated using chronological train-test splits and 5-fold expanding-window walk-forward validation to eliminate temporal data leakage.

| Model | MAE | RMSE | R² | MAPE (%) |
| :--- | :---: | :---: | :---: | :---: |
| Naive Baseline (Yesterday) | 229.30 | 330.10 | -0.5964 | 201.42 |
| Seasonal Naive (Last Week) | 235.17 | 333.37 | -0.6283 | 155.99 |
| Linear Regression | 274.21 | 764.96 | -7.5732 | 197.50 |
| Random Forest | 150.37 | 209.97 | 0.3541 | 137.06 |
| XGBoost Regressor | 152.54 | 213.38 | 0.3329 | 143.10 |

**Walk-Forward Validation (XGBoost, 5 Folds)**: Aggregate MAE = 150.16, R² = 0.3293

---

## Key Differentiators

1. **Baseline Comparisons**: Benchmarked machine learning models against naive heuristics to confirm predictive gain.
2. **Temporal Leakage Prevention**: Strict chronological splits and lag transformations using past observations.
3. **Walk-Forward Validation**: Evaluated performance across expanding temporal windows.
4. **SHAP Interpretability**: Quantified feature contributions to explain model output.
5. **Prediction Intervals**: Provided 90% confidence bounds for risk-aware scheduling.
6. **Recipe Mapping**: Converted item-level demand forecasts into raw ingredient procurement weights.
7. **What-If Analysis**: Simulated operational scenarios to evaluate promotion and weekend impacts.

---

## Technical Stack Summary

- **Language**: Python 3.10
- **Database**: SQLite (SQL DDL, Views, Analytical Queries)
- **Machine Learning**: Scikit-Learn, XGBoost, SHAP
- **Web Application**: Streamlit
- **Business Intelligence**: Power BI
- **Testing**: pytest
- **CI/CD**: GitHub Actions
