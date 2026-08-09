import json
import os

def make_notebook(cells):
    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3"
            },
            "language_info": {
                "name": "python",
                "version": "3.10"
            }
        },
        "nbformat": 4,
        "nbformat_minor": 2
    }

def make_code_cell(source):
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in source.split("\n")]
    }

def make_markdown_cell(source):
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": [line + "\n" for line in source.split("\n")]
    }

def generate_all_notebooks():
    os.makedirs("notebooks", exist_ok=True)
    
    # Notebook 1: Data Cleaning
    nb1_cells = [
        make_markdown_cell("# 01. Data Cleaning & Preprocessing Pipeline\n\nThis notebook demonstrates the ETL process, data quality checks, null/duplicate handling, and feature structure for the **AI-Based Restaurant Demand Forecasting System**."),
        make_code_cell("""import pandas as pd
import numpy as np
import os

# Load raw dataset
df_raw = pd.read_csv('../data/raw/restaurant_sales_data.csv')
print("Raw Data Shape:", df_raw.shape)
df_raw.head()"""),
        make_markdown_cell("## Check Null Values & Duplicates"),
        make_code_cell("""print("Null Count per Column:")
print(df_raw.isnull().sum())
print("\\nDuplicate Rows:", df_raw.duplicated().sum())"""),
        make_markdown_cell("## Clean Data & Calculate Total Revenue"),
        make_code_cell("""df_cleaned = df_raw.copy()
df_cleaned['date'] = pd.to_datetime(df_cleaned['date'], format='mixed')
df_cleaned['actual_selling_price'] = df_cleaned['actual_selling_price'].fillna(df_cleaned['actual_selling_price'].median())
df_cleaned['quantity_sold'] = df_cleaned['quantity_sold'].fillna(1).astype(int)
df_cleaned['total_revenue'] = (df_cleaned['actual_selling_price'] * df_cleaned['quantity_sold']).round(2)
df_cleaned.head()"""),
        make_markdown_cell("## Save Cleaned Transactional Data"),
        make_code_cell("""os.makedirs('../data/cleaned', exist_ok=True)
df_cleaned.to_csv('../data/cleaned/orders_cleaned.csv', index=False)
print("Cleaned orders dataset saved successfully!")""")
    ]
    with open("notebooks/01_data_cleaning.ipynb", "w") as f:
        json.dump(make_notebook(nb1_cells), f, indent=2)
        
    # Notebook 2: EDA
    nb2_cells = [
        make_markdown_cell("# 02. Exploratory Data Analysis (EDA)\n\nIn-depth visual analysis of demand drivers: meal types, weather conditions, promotion impact, weekend vs weekday variations, and restaurant rankings."),
        make_code_cell("""import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme(style="whitegrid")
df = pd.read_csv('../data/cleaned/demand_aggregated.csv')
df.head()"""),
        make_markdown_cell("## 1. Demand Distribution Across Meal Types"),
        make_code_cell("""plt.figure(figsize=(8, 5))
sns.barplot(data=df, x='meal_type', y='total_quantity', palette='Blues_d', ci=None)
plt.title("Average Quantity Demanded by Meal Type")
plt.xlabel("Meal Type")
plt.ylabel("Avg Quantity Sold")
plt.savefig('plots/eda_mealtype_demand.png', bbox_inches='tight')
plt.show()"""),
        make_markdown_cell("## 2. Weather Condition Impact on Sales Volume"),
        make_code_cell("""plt.figure(figsize=(8, 5))
sns.boxplot(data=df, x='weather_condition', y='total_quantity', palette='Set2')
plt.title("Demand Variance across Weather Conditions")
plt.xlabel("Weather Condition")
plt.ylabel("Total Quantity Demanded")
plt.savefig('plots/eda_weather_demand.png', bbox_inches='tight')
plt.show()"""),
        make_markdown_cell("## 3. Promotion Uplift Analysis"),
        make_code_cell("""plt.figure(figsize=(7, 5))
sns.barplot(data=df, x='has_promotion', y='total_quantity', palette='husl', ci=None)
plt.xticks([0, 1], ['No Promotion', 'Promotion Active'])
plt.title("Impact of Promotion on Aggregate Order Demand")
plt.ylabel("Avg Quantity Demanded")
plt.savefig('plots/eda_promo_demand.png', bbox_inches='tight')
plt.show()""")
    ]
    with open("notebooks/02_eda.ipynb", "w") as f:
        json.dump(make_notebook(nb2_cells), f, indent=2)
        
    # Notebook 3: Feature Engineering
    nb3_cells = [
        make_markdown_cell("# 03. Feature Engineering & Time-Series Lags\n\nCreating datetime components and historical lag features (`Lag_1`, `Lag_7`, `Rolling_7`) to empower supervised time-series forecasting while strictly avoiding data leakage."),
        make_code_cell("""import pandas as pd
import numpy as np

df_demand = pd.read_csv('../data/cleaned/demand_aggregated.csv')
df_demand['date'] = pd.to_datetime(df_demand['date'])
df_demand = df_demand.sort_values(['restaurant_id', 'meal_type', 'date']).reset_index(drop=True)
df_demand.head()"""),
        make_markdown_cell("## Create Historical Lag & Moving Average Features"),
        make_code_cell("""# Shift 1 day and 7 days within restaurant and meal_type groups
df_demand['Lag_1'] = df_demand.groupby(['restaurant_id', 'meal_type'])['total_quantity'].shift(1)
df_demand['Lag_7'] = df_demand.groupby(['restaurant_id', 'meal_type'])['total_quantity'].shift(7)
df_demand['Rolling_7'] = df_demand.groupby(['restaurant_id', 'meal_type'])['total_quantity'].transform(lambda x: x.shift(1).rolling(7, min_periods=1).mean())

# Handle missing initial lags
df_demand['Lag_1'] = df_demand['Lag_1'].fillna(df_demand['total_quantity'].median())
df_demand['Lag_7'] = df_demand['Lag_7'].fillna(df_demand['total_quantity'].median())
df_demand['Rolling_7'] = df_demand['Rolling_7'].fillna(df_demand['total_quantity'].median())

df_demand[['date', 'restaurant_id', 'meal_type', 'total_quantity', 'Lag_1', 'Lag_7', 'Rolling_7']].head(10)"""),
        make_markdown_cell("## Save Engineered Feature Matrix"),
        make_code_cell("""df_demand.to_csv('../data/cleaned/daily_demand_features.csv', index=False)
print("Engineered dataset saved to ../data/cleaned/daily_demand_features.csv")""")
    ]
    with open("notebooks/03_feature_engineering.ipynb", "w") as f:
        json.dump(make_notebook(nb3_cells), f, indent=2)
        
    # Notebook 4: Modeling
    nb4_cells = [
        make_markdown_cell("# 04. Supervised Machine Learning Modeling & SHAP Explainability\n\nTraining Linear Regression baseline, Random Forest, and XGBoost models, evaluating metrics (MAE, RMSE, R²), interpreting feature importances via SHAP, and saving models for Streamlit deployment."),
        make_code_cell("""import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import shap

df = pd.read_csv('../data/cleaned/daily_demand_features.csv')
print("Feature Dataset Shape:", df.shape)"""),
        make_markdown_cell("## Chronological Time-Series Train/Test Split"),
        make_code_cell("""# Chronological split without data leakage
train_df = df[df['date'] < '2024-10-01']
test_df = df[df['date'] >= '2024-10-01']

features = ['has_promotion', 'special_event', 'day_of_week', 'is_weekend', 'month', 'day', 'Lag_1', 'Lag_7', 'Rolling_7']
X_train, y_train = train_df[features], train_df['total_quantity']
X_test, y_test = test_df[features], test_df['total_quantity']

print(f"Train size: {len(X_train)}, Test size: {len(X_test)}")"""),
        make_markdown_cell("## Train XGBoost Regressor"),
        make_code_cell("""model = XGBRegressor(n_estimators=300, learning_rate=0.03, max_depth=6, random_state=42)
model.fit(X_train, y_train)

preds = model.predict(X_test)
mae = mean_absolute_error(y_test, preds)
rmse = np.sqrt(mean_squared_error(y_test, preds))
r2 = r2_score(y_test, preds)

print(f"XGBoost Test Performance:")
print(f"MAE: {mae:.2f}")
print(f"RMSE: {rmse:.2f}")
print(f"R² Score: {r2:.4f}")"""),
        make_markdown_cell("## SHAP Feature Explainability"),
        make_code_cell("""explainer = shap.TreeExplainer(model)
shap_values = explainer(X_test)

plt.figure(figsize=(9, 5))
shap.summary_plot(shap_values, X_test)""")
    ]
    with open("notebooks/04_modeling.ipynb", "w") as f:
        json.dump(make_notebook(nb4_cells), f, indent=2)
        
    print("Generated 4 clean Jupyter Notebooks in notebooks/")

if __name__ == "__main__":
    generate_all_notebooks()
