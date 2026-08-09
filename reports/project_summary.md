# Project Summary — Restaurant Demand Intelligence & Operations Optimization System

**Author: Sanman Kadam**

## Executive Summary

An end-to-end **demand intelligence and operations optimization system** built using Python, SQL, XGBoost, SHAP, Streamlit, and Power BI. The system forecasts aggregate restaurant demand per meal shift, then converts predictions into staffing schedules, recipe-based ingredient procurement lists, and risk-adjusted operational plans.

## Technical Stack

| Layer | Technology |
|:---|:---|
| Data Processing | Python 3.10, Pandas, NumPy |
| Database | SQLite (4 tables, 4 views, 10 analytical queries) |
| ML Models | Linear Regression, Random Forest, XGBoost |
| Explainability | SHAP TreeExplainer |
| Baselines | Naive (Yesterday), Seasonal Naive (Last Week) |
| Validation | Walk-Forward (5-fold expanding window) |
| Web App | Streamlit (7 modules incl. What-If Analysis) |
| BI | Power BI (4-page dashboard specification) |
| Testing | pytest (23 unit tests) |
| CI/CD | GitHub Actions |

## Key Results

| Metric | Value |
|:---|:---|
| Dataset | 10,000 transactions, 50 restaurants, 14 menu items |
| Demand Slots | 8,945 aggregated (restaurant × date × meal_type) |
| Features | 20 (calendar + lag + rolling + contextual) |
| Best Model | Random Forest (MAE: 150.37, R²: 0.3541) |
| Walk-Forward MAE | 150.16 (5-fold XGBoost) |
| Prediction Interval | 90% confidence: [−293, +372] |
| Unit Tests | 23 passing |

## Key Differentiators

1. **Naive baselines** demonstrate ML adds measurable value over simple heuristics
2. **Walk-forward validation** provides production-realistic performance estimates
3. **SHAP explainability** interprets predictions in business terms
4. **90% prediction intervals** quantify forecast uncertainty
5. **What-If analysis** compares scenarios (promotion/weather/weekend)
6. **Recipe-based inventory** maps 14 menu items to per-ingredient procurement
7. **Staffing engine** computes recommendations with demand-level bonuses and safety buffers
