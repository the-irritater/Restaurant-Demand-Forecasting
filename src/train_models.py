import os
import json
import joblib
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
import shap

def train_and_evaluate():
    print("=== Training Machine Learning Pipeline ===")
    
    # 1. Load Feature Engineered Dataset
    df = pd.read_csv("data/cleaned/daily_demand_features.csv")
    df['date'] = pd.to_datetime(df['date'])
    df = df.sort_values('date').reset_index(drop=True)
    
    # Define features and target
    target = "total_quantity"
    
    categorical_cols = ["restaurant_type", "meal_type", "weather_condition"]
    numerical_cols = ["has_promotion", "special_event", "day_of_week", "is_weekend", "month", "day", "Lag_1", "Lag_7", "Rolling_7"]
    
    feature_cols = categorical_cols + numerical_cols
    
    X = df[feature_cols]
    y = df[target]
    
    # 2. Chronological Train-Validation-Test Split (Avoiding Data Leakage)
    # Train: < 2024-10-01 (Jan - Sep), Validation: Oct - Nov, Test: Dec 2024 - Jan 2025
    train_mask = df['date'] < '2024-10-01'
    test_mask = df['date'] >= '2024-10-01'
    
    X_train_raw = X[train_mask]
    y_train = y[train_mask]
    
    X_test_raw = X[test_mask]
    y_test = y[test_mask]
    
    print(f"Training samples: {len(X_train_raw)}, Testing samples: {len(X_test_raw)}")
    
    # 3. Preprocessing Transformer (One-Hot Encoding for Categoricals)
    preprocessor = ColumnTransformer(
        transformers=[
            ('cat', OneHotEncoder(drop='first', sparse_output=False, handle_unknown='ignore'), categorical_cols)
        ],
        remainder='passthrough'
    )
    
    preprocessor.fit(X_train_raw)
    
    # Extract feature names after encoding
    cat_feature_names = preprocessor.named_transformers_['cat'].get_feature_names_out(categorical_cols).tolist()
    all_feature_names = cat_feature_names + numerical_cols
    
    X_train = pd.DataFrame(preprocessor.transform(X_train_raw), columns=all_feature_names)
    X_test = pd.DataFrame(preprocessor.transform(X_test_raw), columns=all_feature_names)
    
    # 4. Model 1: Baseline Linear Regression
    lr = LinearRegression()
    lr.fit(X_train, y_train)
    lr_preds = lr.predict(X_test)
    
    lr_mae = mean_absolute_error(y_test, lr_preds)
    lr_rmse = np.sqrt(mean_squared_error(y_test, lr_preds))
    lr_r2 = r2_score(y_test, lr_preds)
    
    # 5. Model 2: Random Forest Regressor
    rf = RandomForestRegressor(n_estimators=200, max_depth=12, random_state=42)
    rf.fit(X_train, y_train)
    rf_preds = rf.predict(X_test)
    
    rf_mae = mean_absolute_error(y_test, rf_preds)
    rf_rmse = np.sqrt(mean_squared_error(y_test, rf_preds))
    rf_r2 = r2_score(y_test, rf_preds)
    
    # 6. Model 3: XGBoost Regressor
    xgb = XGBRegressor(
        n_estimators=300,
        learning_rate=0.03,
        max_depth=6,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42
    )
    xgb.fit(X_train, y_train)
    xgb_preds = xgb.predict(X_test)
    
    xgb_mae = mean_absolute_error(y_test, xgb_preds)
    xgb_rmse = np.sqrt(mean_squared_error(y_test, xgb_preds))
    xgb_r2 = r2_score(y_test, xgb_preds)
    
    # Comparison Results Table
    results = pd.DataFrame({
        "Model": ["Linear Regression (Baseline)", "Random Forest Regressor", "XGBoost Regressor"],
        "MAE": [lr_mae, rf_mae, xgb_mae],
        "RMSE": [lr_rmse, rf_rmse, xgb_rmse],
        "R2 Score": [lr_r2, rf_r2, xgb_r2]
    })
    
    print("\n=== Model Comparison Metrics ===")
    print(results.to_string(index=False))
    
    # Save model artifacts
    os.makedirs("models", exist_ok=True)
    joblib.dump(xgb, "models/demand_model.pkl")
    joblib.dump(rf, "models/random_forest_model.pkl")
    joblib.dump(lr, "models/linear_regression_model.pkl")
    joblib.dump(preprocessor, "models/preprocessor.pkl")
    
    metadata = {
        "features": feature_cols,
        "processed_features": all_feature_names,
        "metrics": {
            "LinearRegression": {"MAE": lr_mae, "RMSE": lr_rmse, "R2": lr_r2},
            "RandomForest": {"MAE": rf_mae, "RMSE": rf_rmse, "R2": rf_r2},
            "XGBoost": {"MAE": xgb_mae, "RMSE": xgb_rmse, "R2": xgb_r2}
        }
    }
    with open("models/model_metadata.json", "w") as f:
        json.dump(metadata, f, indent=4)
        
    print(f"\nModel artifacts saved successfully in models/")
    
    # 7. Feature Importance & SHAP Analysis
    plt.figure(figsize=(10, 6))
    importance = pd.Series(xgb.feature_importances_, index=all_feature_names).sort_values(ascending=True)
    importance.plot(kind='barh', color='#ff6b6b')
    plt.title("XGBoost Demand Model - Feature Importances")
    plt.xlabel("Importance Score")
    plt.tight_layout()
    os.makedirs("notebooks/plots", exist_ok=True)
    plt.savefig("notebooks/plots/feature_importance.png")
    plt.close()
    
    # SHAP Explainability Plot
    explainer = shap.TreeExplainer(xgb)
    shap_values = explainer(X_test)
    
    plt.figure(figsize=(10, 6))
    shap.summary_plot(shap_values, X_test, show=False)
    plt.title("SHAP Summary Plot - Demand Forecasting Factors")
    plt.tight_layout()
    plt.savefig("notebooks/plots/shap_summary.png")
    plt.close()
    
    print("Feature importance and SHAP plots generated at notebooks/plots/")

if __name__ == "__main__":
    train_and_evaluate()
