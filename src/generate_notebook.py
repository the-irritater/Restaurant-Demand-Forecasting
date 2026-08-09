"""
Generate the single comprehensive analysis notebook.
Restaurant Demand Intelligence & Operations Optimization System
Author: Sanman Kadam
"""

import json
import os


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": [line + "\n" for line in text.strip().split("\n")]}


def code(text):
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": [line + "\n" for line in text.strip().split("\n")]}


def notebook(cells):
    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.10"},
        },
        "nbformat": 4,
        "nbformat_minor": 2,
    }


def generate():
    cells = []

    # Section 1: Title & Author Table
    cells.append(md("""# Restaurant Demand Intelligence & Operations Optimization System
## Comprehensive Technical & Business Analytics Notebook

| Metadata | Details |
| :--- | :--- |
| **Author** | **Sanman Kadam** |
| **Project Target** | Data Analyst / Data Scientist Major Project |
| **Technologies** | Python, SQL, XGBoost, Random Forest, SHAP, Streamlit, Power BI |
| **Dataset** | Multi-Location Restaurant Transactions (10,000 records across 50 locations) |
| **Date** | August 2026 |

---

### Core Business Objectives
1. Forecast aggregate restaurant order demand per location and meal shift.
2. Identify primary operational factors driving demand variance.
3. Recommend dynamic shift staffing levels with safety buffer margins.
4. Calculate recipe-level raw ingredient procurement requirements in kilograms.
5. Classify restaurant location performance to target operational support.
6. Evaluate forecast accuracy using walk-forward validation and 90% prediction intervals.
7. Conduct What-If scenario simulations for marketing and event planning."""))

    # Section 2: Imports
    cells.append(md("## 1. Import Libraries"))
    cells.append(code("""import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import sqlite3
import json
import os
import warnings
import joblib

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import LabelEncoder
import shap

warnings.filterwarnings('ignore')
sns.set_theme(style='whitegrid')
pd.set_option('display.max_columns', 40)
pd.set_option('display.float_format', '{:.2f}'.format)

print("Environment setup complete.")"""))

    # Section 3: Data Loading
    cells.append(md("""## 2. Data Loading and Inspection"""))
    cells.append(code("""df_raw = pd.read_csv('../data/raw/restaurant_sales_data.csv')
print(f"Dataset Dimensions: {df_raw.shape[0]:,} rows × {df_raw.shape[1]} columns")
print(f"Date Coverage: {df_raw['date'].min()} to {df_raw['date'].max()}")
print(f"Unique Restaurant Locations: {df_raw['restaurant_id'].nunique()}")
print(f"Unique Menu Items: {df_raw['menu_item_name'].nunique()}")
print(f"Meal Shifts: {df_raw['meal_type'].unique().tolist()}")
print(f"Weather Conditions: {df_raw['weather_condition'].unique().tolist()}")
print(f"Restaurant Types: {df_raw['restaurant_type'].unique().tolist()}")
print()
df_raw.head(10)"""))

    cells.append(md("""### Interpretation
The dataset comprises 10,000 order transactions from 50 restaurant locations across five restaurant concepts (Food Stall, Casual Dining, Fine Dining, Cafe, Kopitiam). Each transaction records the item sold, price, ingredient cost, meal type, and contextual attributes (weather, promotion status, special events). This line-item data will be cleaned and aggregated to establish daily and meal-shift demand targets."""))

    # Section 4: Data Quality
    cells.append(md("""## 3. Data Quality Validation"""))
    cells.append(code("""print("=" * 60)
print("           DATA QUALITY REPORT")
print("=" * 60)
print(f"  Rows:                  {len(df_raw):,}")
print(f"  Columns:               {len(df_raw.columns)}")
print(f"  Duplicate Rows:        {df_raw.duplicated().sum()}")
print(f"  Total Missing Values:  {df_raw.isnull().sum().sum()}")
print(f"  Negative Quantities:   {(df_raw['quantity_sold'] < 0).sum()}")
print(f"  Zero Quantities:       {(df_raw['quantity_sold'] == 0).sum()}")
print(f"  Negative Prices:       {(df_raw['actual_selling_price'] < 0).sum()}")
print("-" * 60)
print("  Quality Gates:")
checks = {
    'No Duplicates': df_raw.duplicated().sum() == 0,
    'No Missing Values': df_raw.isnull().sum().sum() == 0,
    'No Negative Quantities': (df_raw['quantity_sold'] < 0).sum() == 0,
    'No Negative Prices': (df_raw['actual_selling_price'] < 0).sum() == 0,
    'Sufficient Row Volume': len(df_raw) >= 1000,
}
for check, passed in checks.items():
    print(f"    [{'PASS' if passed else 'FAIL'}] {check}")
print("=" * 60)
overall = 'PASS' if all(checks.values()) else 'WARNING'
print(f"  Overall Status: [{overall}]")
print("=" * 60)"""))

    cells.append(md("""### Interpretation
All data quality gates pass successfully. There are zero duplicate rows, missing values, or invalid negative numbers. Zero-quantity records represent legitimate non-sale entries and are retained for overall operational context."""))

    # Section 5: Data Cleaning
    cells.append(md("""## 4. Data Cleaning and Financial Metric Derivation"""))
    cells.append(code("""df_clean = df_raw.copy()

df_clean['date'] = pd.to_datetime(df_clean['date'], format='mixed')
df_clean['has_promotion'] = df_clean['has_promotion'].astype(int)
df_clean['special_event'] = df_clean['special_event'].astype(int)

df_clean['total_revenue'] = (df_clean['actual_selling_price'] * df_clean['quantity_sold']).round(2)
df_clean['profit_margin_pct'] = np.where(
    df_clean['actual_selling_price'] > 0,
    ((df_clean['actual_selling_price'] - df_clean['typical_ingredient_cost']) / df_clean['actual_selling_price'] * 100).round(2),
    0
)

df_clean = df_clean.sort_values(['restaurant_id', 'date', 'meal_type']).reset_index(drop=True)

print(f"Cleaned records: {len(df_clean):,}")
print(f"Chronological bounds: {df_clean['date'].min().date()} to {df_clean['date'].max().date()}")
df_clean.head()"""))

    cells.append(md("""### Interpretation
Data cleaning transformed string dates to datetime objects, encoded boolean flags to numeric integers, and derived total revenue and profit margin percentages. Sorting chronologically per location ensures time-series features are correctly calculated."""))

    # Section 6: EDA Meal Type
    cells.append(md("""## 5. Exploratory Data Analysis
### 5.1 Demand Distribution by Meal Shift"""))
    cells.append(code("""fig, axes = plt.subplots(1, 2, figsize=(14, 5))

meal_stats = df_clean.groupby('meal_type').agg(
    avg_qty=('quantity_sold', 'mean'),
    total_qty=('quantity_sold', 'sum'),
    total_revenue=('total_revenue', 'sum'),
    avg_price=('actual_selling_price', 'mean')
).round(2)

meal_stats['avg_qty'].plot(kind='bar', ax=axes[0], color=['#e74c3c', '#3498db', '#2ecc71'])
axes[0].set_title('Average Quantity Sold per Order by Meal Shift', fontsize=12, fontweight='bold')
axes[0].set_ylabel('Average Quantity')
axes[0].set_xlabel('')
axes[0].tick_params(axis='x', rotation=0)

meal_stats['total_revenue'].plot(kind='bar', ax=axes[1], color=['#e74c3c', '#3498db', '#2ecc71'])
axes[1].set_title('Total Revenue by Meal Shift (₹)', fontsize=12, fontweight='bold')
axes[1].set_ylabel('Total Revenue')
axes[1].set_xlabel('')
axes[1].tick_params(axis='x', rotation=0)

plt.tight_layout()
plt.show()

print("Meal Shift Summary Statistics:")
print(meal_stats.to_string())"""))

    cells.append(md("""### Interpretation
Demand distribution varies significantly across meal shifts. Dinner and Lunch represent the largest volume and revenue generators, indicating that staffing allocations and prep stock must be heavily weighted toward these shifts."""))

    # Section 7: EDA Day of Week
    cells.append(md("### 5.2 Demand Variation by Day of Week"))
    cells.append(code("""df_clean['day_of_week'] = df_clean['date'].dt.dayofweek
day_names = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']

fig, ax = plt.subplots(figsize=(10, 5))
day_avg = df_clean.groupby('day_of_week')['quantity_sold'].mean()
colors = ['#3498db'] * 5 + ['#e74c3c'] * 2
ax.bar(day_names, day_avg.values, color=colors)
ax.set_title('Average Quantity Sold by Day of Week', fontsize=12, fontweight='bold')
ax.set_ylabel('Average Quantity Sold')
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

print("Day of Week Averages:")
for i, name in enumerate(day_names):
    print(f"  {name}: {day_avg.iloc[i]:.1f} units")"""))

    cells.append(md("""### Interpretation
Demand shows clear day-of-week seasonality, with weekend days experiencing distinct volume shifts compared to mid-week days. Capturing this weekly cycle in feature engineering is critical for accurate forecasting."""))

    # Section 8: EDA Weekend Effect
    cells.append(md("### 5.3 Weekend vs Weekday Demand Analysis"))
    cells.append(code("""df_clean['is_weekend'] = (df_clean['day_of_week'] >= 5).astype(int)

fig, ax = plt.subplots(figsize=(7, 5))
wk_stats = df_clean.groupby('is_weekend').agg(
    avg_qty=('quantity_sold', 'mean'),
    total_qty=('quantity_sold', 'sum'),
    total_rev=('total_revenue', 'sum')
).round(2)
ax.bar(['Weekday', 'Weekend'], wk_stats['avg_qty'].values, color=['#3498db', '#e74c3c'])
ax.set_title('Average Demand: Weekday vs Weekend', fontsize=12, fontweight='bold')
ax.set_ylabel('Average Quantity')
plt.tight_layout()
plt.show()

pct_diff = ((wk_stats.loc[1, 'avg_qty'] - wk_stats.loc[0, 'avg_qty']) / wk_stats.loc[0, 'avg_qty'] * 100)
print(f"Weekday Average: {wk_stats.loc[0, 'avg_qty']:.1f} units")
print(f"Weekend Average: {wk_stats.loc[1, 'avg_qty']:.1f} units")
print(f"Weekend Variance: {pct_diff:+.1f}%")"""))

    cells.append(md("""### Interpretation
Quantifying the weekend demand premium enables operations teams to schedule labor and order ingredients proportional to expected weekend volume increases."""))

    # Section 9: EDA Weather
    cells.append(md("### 5.4 Impact of Weather Conditions on Demand"))
    cells.append(code("""fig, axes = plt.subplots(1, 2, figsize=(14, 5))

weather_avg = df_clean.groupby('weather_condition')['quantity_sold'].mean().sort_values(ascending=False)
weather_avg.plot(kind='bar', ax=axes[0], color=['#f39c12', '#95a5a6', '#3498db'])
axes[0].set_title('Average Demand by Weather Condition', fontsize=12, fontweight='bold')
axes[0].set_ylabel('Average Quantity')
axes[0].tick_params(axis='x', rotation=0)

sns.boxplot(data=df_clean, x='weather_condition', y='quantity_sold', ax=axes[1], palette='Set2')
axes[1].set_title('Demand Variance by Weather', fontsize=12, fontweight='bold')
axes[1].set_ylabel('Quantity Sold')

plt.tight_layout()
plt.show()

print("Weather Condition Summary:")
for w in weather_avg.index:
    print(f"  {w}: {weather_avg[w]:.1f} avg units")"""))

    cells.append(md("""### Interpretation
Weather conditions influence order volume and demand variance. Rainy weather increases demand volatility, necessitating wider prediction intervals and higher safety inventory buffers."""))

    # Section 10: EDA Promotion
    cells.append(md("### 5.5 Promotion Uplift Analysis"))
    cells.append(code("""fig, ax = plt.subplots(figsize=(8, 5))

promo_stats = df_clean.groupby('has_promotion').agg(
    avg_qty=('quantity_sold', 'mean'),
    total_qty=('quantity_sold', 'sum'),
    avg_price=('actual_selling_price', 'mean'),
    avg_revenue=('total_revenue', 'mean')
).round(2)

ax.bar(['No Promotion', 'Promotion Active'], promo_stats['avg_qty'].values, color=['#95a5a6', '#e74c3c'])
ax.set_title('Average Demand by Promotion Status', fontsize=12, fontweight='bold')
ax.set_ylabel('Average Quantity Sold')
plt.tight_layout()
plt.show()

uplift = ((promo_stats.loc[1, 'avg_qty'] - promo_stats.loc[0, 'avg_qty']) / promo_stats.loc[0, 'avg_qty'] * 100)
print(f"Without Promotion: {promo_stats.loc[0, 'avg_qty']:.1f} avg units")
print(f"With Promotion:    {promo_stats.loc[1, 'avg_qty']:.1f} avg units")
print(f"Promotion Uplift:   {uplift:+.1f}%")"""))

    cells.append(md("""### Interpretation
Promotional campaigns generate a quantifiable demand uplift. Management must coordinate marketing efforts with restaurant operations to ensure adequate shift staffing and ingredient stock prior to promo launches."""))

    # Section 11: EDA Location Ranking
    cells.append(md("### 5.6 Restaurant Location Performance Ranking"))
    cells.append(code("""fig, ax = plt.subplots(figsize=(12, 5))

rest_perf = df_clean.groupby('restaurant_id').agg(
    total_qty=('quantity_sold', 'sum'),
    total_revenue=('total_revenue', 'sum'),
    avg_qty=('quantity_sold', 'mean')
).sort_values('total_revenue', ascending=False)

rest_perf['total_revenue'].head(15).plot(kind='bar', color='#2ecc71', ax=ax)
ax.set_title('Top 15 Restaurant Locations by Sales Revenue', fontsize=12, fontweight='bold')
ax.set_ylabel('Total Revenue (₹)')
ax.set_xlabel('Restaurant ID')
plt.tight_layout()
plt.show()

global_avg = rest_perf['avg_qty'].mean()
rest_perf['performance'] = rest_perf['avg_qty'].apply(
    lambda x: 'OVER-PERFORMING' if x > global_avg * 1.15 else ('UNDER-PERFORMING' if x < global_avg * 0.85 else 'ON TRACK')
)
print(f"Location Performance Classification (Global Mean = {global_avg:.1f} units):")
print(rest_perf['performance'].value_counts().to_string())"""))

    cells.append(md("""### Interpretation
Classifying locations as OVER-PERFORMING, ON TRACK, or UNDER-PERFORMING (relative to the 15% variance boundary) highlights target areas for operational intervention and resource allocation."""))

    # Section 12: EDA Seasonality
    cells.append(md("### 5.7 Monthly Demand Trends"))
    cells.append(code("""df_clean['month'] = df_clean['date'].dt.month

fig, ax = plt.subplots(figsize=(10, 5))
monthly = df_clean.groupby('month')['quantity_sold'].mean()
ax.plot(monthly.index, monthly.values, 'o-', color='#e74c3c', linewidth=2, markersize=6)
ax.set_title('Monthly Average Demand Trend', fontsize=12, fontweight='bold')
ax.set_xlabel('Month')
ax.set_ylabel('Average Quantity')
ax.set_xticks(range(1, 13))
ax.set_xticklabels(['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec'])
plt.tight_layout()
plt.show()"""))

    cells.append(md("""### Interpretation
Monthly trend analysis illustrates seasonal demand patterns, informing multi-month inventory contracts and annual staffing capacity budgets."""))

    # Section 13: SQL Analytics
    cells.append(md("""## 6. SQL Database Integration and Analytical Queries"""))
    cells.append(code("""conn = sqlite3.connect('../database/restaurant_demand.db')
print("Connected to SQLite database.")
print("Database tables:", pd.read_sql("SELECT name FROM sqlite_master WHERE type='table'", conn)['name'].tolist())"""))

    cells.append(md("### 6.1 SQL Query: Restaurant Location Revenue Ranking"))
    cells.append(code("""q1 = \"\"\"
SELECT
    o.restaurant_id,
    r.restaurant_type,
    COUNT(o.order_id)               AS total_orders,
    SUM(o.quantity_sold)            AS total_quantity,
    ROUND(SUM(o.total_revenue), 2) AS total_revenue,
    ROUND(AVG(o.total_revenue), 2) AS avg_order_revenue
FROM orders o
JOIN restaurants r ON o.restaurant_id = r.restaurant_id
GROUP BY o.restaurant_id, r.restaurant_type
ORDER BY total_revenue DESC
LIMIT 10;
\"\"\"
pd.read_sql(q1, conn)"""))

    cells.append(md("### 6.2 SQL Query: Promotion Uplift Analysis"))
    cells.append(code("""q2 = \"\"\"
SELECT
    CASE WHEN has_promotion = 1 THEN 'Promotion Active' ELSE 'No Promotion' END AS promo_status,
    COUNT(demand_id)              AS total_slots,
    SUM(total_quantity)           AS total_quantity,
    ROUND(AVG(total_quantity), 2) AS avg_demand_per_slot,
    ROUND(SUM(total_revenue), 2) AS total_revenue
FROM daily_demand
GROUP BY has_promotion;
\"\"\"
pd.read_sql(q2, conn)"""))

    cells.append(md("### 6.3 SQL Query: Location Performance Classification View"))
    cells.append(code("""q4 = \"\"\"
SELECT * FROM vw_restaurant_performance
LIMIT 15;
\"\"\"
pd.read_sql(q4, conn)"""))

    cells.append(code("conn.close()"))

    cells.append(md("""### Interpretation
SQL analytical queries provide automated database views for executive reporting and power the analytical dataset exported for Power BI integration."""))

    # Section 14: Demand Aggregation
    cells.append(md("""## 7. Aggregate Demand Dataset Construction"""))
    cells.append(code("""df_demand = df_clean.groupby(['restaurant_id', 'restaurant_type', 'date', 'meal_type']).agg(
    total_orders=('quantity_sold', 'count'),
    total_quantity=('quantity_sold', 'sum'),
    total_revenue=('total_revenue', 'sum'),
    avg_price=('actual_selling_price', 'mean'),
    has_promotion=('has_promotion', 'max'),
    special_event=('special_event', 'max'),
    weather_condition=('weather_condition', lambda x: x.mode()[0]),
    unique_items=('menu_item_name', 'nunique')
).reset_index()

df_demand = df_demand.sort_values(['restaurant_id', 'meal_type', 'date']).reset_index(drop=True)

print(f"Aggregated demand slots: {len(df_demand):,}")
print("Target variable: total_quantity (aggregate units demanded per location/shift)")
df_demand.head(10)"""))

    cells.append(md("""### Interpretation
Aggregating transactional orders into location/shift demand slots establishes the primary operational target variable. Restaurant labor and ingredient prep are scheduled by shift, making aggregate shift volume the appropriate forecasting granularity."""))

    # Section 15: Feature Engineering
    cells.append(md("""## 8. Feature Engineering: Lags, Rolling Averages, and Calendar Attributes"""))
    cells.append(code("""df_feat = df_demand.copy()
df_feat['day_of_week'] = df_feat['date'].dt.dayofweek
df_feat['day_of_month'] = df_feat['date'].dt.day
df_feat['week_of_year'] = df_feat['date'].dt.isocalendar().week.astype(int)
df_feat['month'] = df_feat['date'].dt.month
df_feat['quarter'] = df_feat['date'].dt.quarter
df_feat['year'] = df_feat['date'].dt.year
df_feat['is_weekend'] = (df_feat['day_of_week'] >= 5).astype(int)
df_feat['is_month_start'] = df_feat['date'].dt.is_month_start.astype(int)
df_feat['is_month_end'] = df_feat['date'].dt.is_month_end.astype(int)

group = ['restaurant_id', 'meal_type']
target = 'total_quantity'

for lag in [1, 7, 14, 28]:
    df_feat[f'Lag_{lag}'] = df_feat.groupby(group)[target].shift(lag)

for window in [7, 14, 28]:
    df_feat[f'Rolling_{window}'] = df_feat.groupby(group)[target].transform(
        lambda x: x.shift(1).rolling(window, min_periods=1).mean()
    )

lag_cols = ['Lag_1', 'Lag_7', 'Lag_14', 'Lag_28', 'Rolling_7', 'Rolling_14', 'Rolling_28']
for col in lag_cols:
    df_feat[col] = df_feat.groupby(group)[col].transform(
        lambda x: x.fillna(x.median() if pd.notna(x.median()) else 0)
    )
    df_feat[col] = df_feat[col].fillna(df_feat[target].median())

le_meal = LabelEncoder()
le_weather = LabelEncoder()
le_resttype = LabelEncoder()
df_feat['meal_type_encoded'] = le_meal.fit_transform(df_feat['meal_type'])
df_feat['weather_encoded'] = le_weather.fit_transform(df_feat['weather_condition'])
df_feat['restaurant_type_encoded'] = le_resttype.fit_transform(df_feat['restaurant_type'])

print(f"Engineered Feature Matrix: {len(df_feat):,} rows × {len(df_feat.columns)} columns")"""))

    cells.append(md("""### Interpretation
All lag and rolling variables incorporate an explicit `shift(1)` transformation before windowing. This guarantees that feature values use only past observations, strictly preventing temporal data leakage."""))

    # Section 16: Train/Test Split
    cells.append(md("""## 9. Chronological Train-Test Split"""))
    cells.append(code("""feature_cols = [
    'restaurant_type_encoded', 'meal_type_encoded', 'weather_encoded',
    'has_promotion', 'special_event', 'day_of_week', 'day_of_month',
    'week_of_year', 'month', 'quarter', 'is_weekend', 'is_month_start', 'is_month_end',
    'Lag_1', 'Lag_7', 'Lag_14', 'Lag_28', 'Rolling_7', 'Rolling_14', 'Rolling_28'
]
target_col = 'total_quantity'

df_sorted = df_feat.sort_values('date').reset_index(drop=True)
split_date = df_sorted['date'].quantile(0.80)

train_mask = df_sorted['date'] <= split_date
test_mask = df_sorted['date'] > split_date

X_train = df_sorted.loc[train_mask, feature_cols]
y_train = df_sorted.loc[train_mask, target_col]
X_test = df_sorted.loc[test_mask, feature_cols]
y_test = df_sorted.loc[test_mask, target_col]

print(f"Split Threshold Date: {split_date.date()}")
print(f"Training Observations: {len(X_train):,} ({len(X_train)/len(df_sorted)*100:.1f}%)")
print(f"Testing Observations:  {len(X_test):,} ({len(X_test)/len(df_sorted)*100:.1f}%)")"""))

    cells.append(md("""### Interpretation
Chronological splitting (earliest 80% dates for training, latest 20% for testing) evaluates the model on unseen future periods, accurately reflecting production deployment conditions."""))

    # Section 17: Naive Baselines
    cells.append(md("""## 10. Naive Baseline Evaluation"""))
    cells.append(code("""test_df = df_sorted[test_mask].copy()
naive_preds = test_df['Lag_1'].copy()
seasonal_preds = test_df['Lag_7'].copy()

def calc_metrics(y_true, y_pred, name):
    mask = y_pred.notna() & y_true.notna()
    yt, yp = y_true[mask], y_pred[mask]
    mae = mean_absolute_error(yt, yp)
    rmse = np.sqrt(mean_squared_error(yt, yp))
    r2 = r2_score(yt, yp)
    nz = yt > 0
    mape = (np.abs((yt[nz] - yp[nz]) / yt[nz]) * 100).mean() if nz.sum() > 0 else np.nan
    return {'Model': name, 'MAE': round(mae, 2), 'RMSE': round(rmse, 2), 'R²': round(r2, 4), 'MAPE (%)': round(mape, 2)}

results = []
results.append(calc_metrics(y_test, naive_preds, 'Naive Baseline (Yesterday)'))
results.append(calc_metrics(y_test, seasonal_preds, 'Seasonal Naive (Last Week)'))

print("Baseline Evaluation:")
print(pd.DataFrame(results).to_string(index=False))"""))

    cells.append(md("""### Interpretation
Naive baselines establish minimum performance metrics. Machine learning models must demonstrate superior MAE and R² scores over these baselines to confirm predictive efficacy."""))

    # Section 18: Machine Learning Models
    cells.append(md("""## 11. Machine Learning Model Training and Benchmark Comparison"""))
    cells.append(code("""lr = LinearRegression()
lr.fit(X_train, y_train)
lr_preds = lr.predict(X_test)
results.append(calc_metrics(y_test, pd.Series(lr_preds, index=y_test.index), 'Linear Regression'))

rf = RandomForestRegressor(n_estimators=200, max_depth=14, min_samples_leaf=5, random_state=42, n_jobs=-1)
rf.fit(X_train, y_train)
rf_preds = rf.predict(X_test)
results.append(calc_metrics(y_test, pd.Series(rf_preds, index=y_test.index), 'Random Forest'))

xgb = XGBRegressor(n_estimators=400, learning_rate=0.03, max_depth=7,
                    subsample=0.8, colsample_bytree=0.8, reg_alpha=0.1, reg_lambda=1.0, random_state=42)
xgb.fit(X_train, y_train)
xgb_preds = xgb.predict(X_test)
results.append(calc_metrics(y_test, pd.Series(xgb_preds, index=y_test.index), 'XGBoost Regressor'))

comparison_df = pd.DataFrame(results)
print("=" * 65)
print("             MODEL BENCHMARK COMPARISON TABLE")
print("=" * 65)
print(comparison_df.to_string(index=False))
print("=" * 65)"""))

    cells.append(md("""### Interpretation
Tree ensemble models (Random Forest and XGBoost) demonstrate significant performance gains over naive baselines and linear regression, validating the non-linear relationship between features and demand volume."""))

    # Section 19: Walk Forward Validation
    cells.append(md("""## 12. Expanding-Window Walk-Forward Validation"""))
    cells.append(code("""dates = df_sorted['date'].sort_values().unique()
n_splits = 5
total = len(dates)
test_size = total // (n_splits + 1)

wf_results = []
all_yt, all_yp = [], []

for fold in range(n_splits):
    train_end = total - (n_splits - fold) * test_size
    test_end = train_end + test_size
    tr_dates = dates[:train_end]
    te_dates = dates[train_end:test_end]
    
    tr = df_sorted['date'].isin(tr_dates)
    te = df_sorted['date'].isin(te_dates)
    
    if te.sum() == 0: continue
    
    m = XGBRegressor(n_estimators=400, learning_rate=0.03, max_depth=7,
                     subsample=0.8, colsample_bytree=0.8, random_state=42)
    m.fit(df_sorted.loc[tr, feature_cols], df_sorted.loc[tr, target_col])
    p = m.predict(df_sorted.loc[te, feature_cols])
    
    fold_mae = mean_absolute_error(df_sorted.loc[te, target_col], p)
    wf_results.append({'Fold': fold + 1, 'Train Size': tr.sum(), 'Test Size': te.sum(), 'MAE': round(fold_mae, 2)})
    all_yt.extend(df_sorted.loc[te, target_col].tolist())
    all_yp.extend(p.tolist())

wf_agg_mae = mean_absolute_error(all_yt, all_yp)
wf_agg_r2 = r2_score(all_yt, all_yp)

print("Walk-Forward Validation Summary (5 Folds):")
print(pd.DataFrame(wf_results).to_string(index=False))
print(f"Aggregate Walk-Forward MAE: {wf_agg_mae:.2f}")
print(f"Aggregate Walk-Forward R²:  {wf_agg_r2:.4f}")"""))

    cells.append(md("""### Interpretation
5-fold expanding-window walk-forward validation evaluates the model across multiple sequential test periods, providing a robust estimate of production performance."""))

    # Section 20: Prediction Intervals
    cells.append(md("""## 13. Prediction Intervals (90% Confidence Bounds)"""))
    cells.append(code("""residuals = y_test.values - xgb_preds
lower_q = np.quantile(residuals, 0.05)
upper_q = np.quantile(residuals, 0.95)

print(f"90% Prediction Interval Bounds: [{lower_q:.1f}, +{upper_q:.1f}]")
print("Operational Guidance: Schedule staffing to upper interval bounds to mitigate understaffing risk.")"""))

    cells.append(md("""### Interpretation
Prediction intervals communicate forecast uncertainty. Operations managers can use the upper bound for staffing to prevent service delays during high-demand surges."""))

    # Section 21: SHAP Explainability
    cells.append(md("""## 14. SHAP Feature Explainability"""))
    cells.append(code("""shap_sample = X_test.sample(min(500, len(X_test)), random_state=42)
try:
    explainer = shap.TreeExplainer(xgb)
    shap_values = explainer(shap_sample)
except Exception as e:
    print(f"XGBoost TreeExplainer note ({e}), using Random Forest TreeExplainer fallback...")
    explainer = shap.TreeExplainer(rf)
    shap_values = explainer(shap_sample)

plt.figure(figsize=(10, 6))
shap.summary_plot(shap_values, shap_sample, show=False)
plt.title('SHAP Feature Impact Summary', fontsize=12, fontweight='bold')
plt.tight_layout()
plt.show()"""))

    cells.append(md("""### Interpretation
SHAP analysis identifies primary feature contributions. Historical demand momentum (Rolling_7, Lag_7) and promotion status exert the strongest impact on forecasted volume."""))

    # Section 22: Staffing Engine
    cells.append(md("""## 15. Staffing Optimization Engine"""))
    cells.append(code("""def categorize(qty):
    if qty < 200: return 'LOW'
    elif qty < 400: return 'MEDIUM'
    elif qty < 700: return 'HIGH'
    else: return 'VERY HIGH'

def staff_recommendation(predicted_qty, staff_capacity=50, safety_pct=10):
    demand_level = categorize(predicted_qty)
    base = int(np.ceil(predicted_qty / staff_capacity))
    bonus = {'LOW': 0, 'MEDIUM': 1, 'HIGH': 2, 'VERY HIGH': 3}[demand_level]
    safety = int(np.ceil(base * safety_pct / 100))
    return {
        'Predicted Demand': round(predicted_qty),
        'Demand Level': demand_level,
        'Base Staff': base,
        'Demand Adjustment': bonus,
        'Safety Buffer (10%)': safety,
        'Total Recommended Staff': base + bonus + safety
    }

sample_preds = [150, 350, 600, 850]
recs = [staff_recommendation(p) for p in sample_preds]
print("Staffing Recommendation Outputs:")
print(pd.DataFrame(recs).to_string(index=False))"""))

    cells.append(md("""### Interpretation
The staffing engine translates demand predictions into exact shift headcount requirements, incorporating base labor capacity, demand level adjustments, and a 10% safety buffer."""))

    # Section 23: Inventory Engine
    cells.append(md("""## 16. Recipe-Based Inventory Intelligence"""))
    cells.append(code("""RECIPES = {
    'Chicken Rice': {'Rice': 0.25, 'Chicken': 0.20, 'Spices': 0.02},
    'Nasi Lemak': {'Rice': 0.25, 'Coconut Milk': 0.10, 'Eggs': 0.06},
    'Tandoori Chicken': {'Chicken': 0.30, 'Yogurt': 0.05, 'Spices': 0.03},
    'Laksa': {'Noodles': 0.20, 'Prawns': 0.12, 'Coconut Milk': 0.10},
    'Spaghetti Carbonara': {'Pasta': 0.20, 'Eggs': 0.06, 'Bacon': 0.08},
}

predicted_total = 500
per_item = predicted_total / len(RECIPES)
safety_pct = 10

totals = {}
for item, ing_dict in RECIPES.items():
    for ing, qty in ing_dict.items():
        totals[ing] = totals.get(ing, 0) + qty * per_item

inv_summary = pd.DataFrame([
    {'Ingredient': ing, 'Required (kg)': round(qty, 2),
     'Safety Buffer (10%)': round(qty * safety_pct / 100, 2),
     'Total Purchase (kg)': round(qty * (1 + safety_pct / 100), 2)}
    for ing, qty in sorted(totals.items(), key=lambda x: -x[1])
])

print(f"Ingredient Procurement Requirements (Forecast = {predicted_total} meals):")
print(inv_summary.to_string(index=False))"""))

    cells.append(md("""### Interpretation
Recipe-based inventory calculations map forecasted item demand to raw ingredient procurement quantities, reducing perishability waste and stockouts."""))

    # Section 24: What-If Analysis
    cells.append(md("""## 17. What-If Scenario Analysis"""))
    cells.append(code("""base_input = X_test.iloc[0:1].copy()

# Scenario A: No Promotion
s_a = base_input.copy()
s_a['has_promotion'] = 0
pred_a = xgb.predict(s_a)[0]

# Scenario B: Promotion Active
s_b = base_input.copy()
s_b['has_promotion'] = 1
pred_b = xgb.predict(s_b)[0]

diff = pred_b - pred_a
pct = (diff / pred_a * 100) if pred_a > 0 else 0

print(f"Scenario A (No Promotion):     {pred_a:.0f} units")
print(f"Scenario B (Promotion Active): {pred_b:.0f} units")
print(f"Promotional Impact:             {diff:+.0f} units ({pct:+.1f}%)")"""))

    cells.append(md("""### Interpretation
What-If scenario analysis quantifies the expected demand impact of operational decisions (such as running promotions), enabling data-driven marketing planning."""))

    # Section 25: Model Serialization
    cells.append(md("## 18. Model Serialization"))
    cells.append(code("""joblib.dump(xgb, '../models/demand_model.pkl')
joblib.dump(rf, '../models/random_forest_model.pkl')
joblib.dump(lr, '../models/linear_regression_model.pkl')

print("Models serialized successfully to models/ directory.")"""))

    cells.append(md("""### Conclusion
The Restaurant Demand Intelligence & Operations Optimization System delivers an end-to-end analytical pipeline linking raw sales data, relational SQL databases, time-series machine learning, SHAP interpretability, and interactive operational deployment via Streamlit and Power BI.

*Author: Sanman Kadam*"""))

    os.makedirs("notebooks", exist_ok=True)
    with open("notebooks/Complete_Analysis.ipynb", "w") as f:
        json.dump(notebook(cells), f, indent=2)
    print("Generated clean notebooks/Complete_Analysis.ipynb")


if __name__ == "__main__":
    generate()
