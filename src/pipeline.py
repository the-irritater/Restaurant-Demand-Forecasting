"""
Master Pipeline — End-to-End Data → Validation → Cleaning → Features → SQL → ML → SHAP → Operations
Restaurant Demand Intelligence & Operations Optimization System
Author: Sanman Kadam
"""

import os
import sys
import json
import warnings
import joblib
import numpy as np
import pandas as pd

# Matplotlib non-interactive backend
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

warnings.filterwarnings("ignore")

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data.validator import validate_raw_data, save_quality_report, print_quality_report
from src.data.cleaner import clean_orders, aggregate_demand
from src.features.engineer import (
    create_datetime_features,
    create_lag_features,
    encode_categoricals,
    get_feature_columns,
    get_target_column,
)
from src.models.baselines import naive_forecast, seasonal_naive_forecast, evaluate_baseline
from src.models.trainer import (
    get_models,
    evaluate_model,
    walk_forward_validation,
    compute_prediction_intervals,
    forecast_accuracy_by_group,
)
from src.operations.staffing import categorize_demand, recommend_staff
from src.operations.inventory import estimate_aggregate_ingredients, get_recipe_dataframe
from src.database.manager import DatabaseManager

# ─── XGBoost / SHAP ────────────────────────────────────────────
from xgboost import XGBRegressor
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
import shap


def run_pipeline():
    print("=" * 70)
    print("  RESTAURANT DEMAND INTELLIGENCE — FULL PIPELINE")
    print("=" * 70)

    os.makedirs("data/cleaned", exist_ok=True)
    os.makedirs("data/processed", exist_ok=True)
    os.makedirs("data/features", exist_ok=True)
    os.makedirs("models", exist_ok=True)
    os.makedirs("notebooks/plots", exist_ok=True)
    os.makedirs("reports", exist_ok=True)
    os.makedirs("dashboard/power_bi_data_exports", exist_ok=True)

    # ═══════════════════════════════════════════════════════════
    # PHASE 1: DATA LOADING & VALIDATION
    # ═══════════════════════════════════════════════════════════
    print("\n▶ Phase 1: Data Loading & Validation")
    df_raw = pd.read_csv("data/raw/restaurant_sales_data.csv")
    report = validate_raw_data(df_raw)
    print_quality_report(report)
    save_quality_report(report, "reports/data_quality_report.json")

    # ═══════════════════════════════════════════════════════════
    # PHASE 2: DATA CLEANING
    # ═══════════════════════════════════════════════════════════
    print("\n▶ Phase 2: Data Cleaning")
    df_clean = clean_orders(df_raw)
    df_clean.to_csv("data/cleaned/orders_cleaned.csv", index=False)
    print(f"  Cleaned orders: {len(df_clean)} rows → data/cleaned/orders_cleaned.csv")

    # ═══════════════════════════════════════════════════════════
    # PHASE 3: DEMAND AGGREGATION
    # ═══════════════════════════════════════════════════════════
    print("\n▶ Phase 3: Demand Aggregation")
    df_demand = aggregate_demand(df_clean)
    df_demand.to_csv("data/processed/demand_aggregated.csv", index=False)
    print(f"  Aggregated slots: {len(df_demand)} → data/processed/demand_aggregated.csv")

    # ═══════════════════════════════════════════════════════════
    # PHASE 4: FEATURE ENGINEERING
    # ═══════════════════════════════════════════════════════════
    print("\n▶ Phase 4: Feature Engineering")
    df_feat = create_datetime_features(df_demand)
    df_feat = create_lag_features(df_feat)
    df_feat, encoders = encode_categoricals(df_feat)
    df_feat.to_csv("data/features/demand_features.csv", index=False)
    print(f"  Feature dataset: {len(df_feat)} rows, {len(df_feat.columns)} columns → data/features/demand_features.csv")

    # Save encoders
    joblib.dump(encoders, "models/label_encoders.pkl")

    # ═══════════════════════════════════════════════════════════
    # PHASE 5: SQL DATABASE POPULATION
    # ═══════════════════════════════════════════════════════════
    print("\n▶ Phase 5: SQL Database Population")
    db = DatabaseManager()
    db.populate_all(df_clean, df_feat)
    print(f"  Tables created: {db.get_table_names()}")

    # ═══════════════════════════════════════════════════════════
    # PHASE 6: EDA PLOT GENERATION
    # ═══════════════════════════════════════════════════════════
    print("\n▶ Phase 6: Generating EDA Plots")
    sns.set_theme(style="whitegrid")
    plot_dir = "notebooks/plots"

    # Meal type demand
    fig, ax = plt.subplots(figsize=(8, 5))
    meal_avg = df_feat.groupby("meal_type")["total_quantity"].mean().sort_values(ascending=False)
    meal_avg.plot(kind="bar", color=["#e74c3c", "#3498db", "#2ecc71"], ax=ax)
    ax.set_title("Average Demand by Meal Type", fontsize=14, fontweight="bold")
    ax.set_ylabel("Avg Quantity")
    ax.set_xlabel("Meal Type")
    plt.xticks(rotation=0)
    plt.tight_layout()
    plt.savefig(f"{plot_dir}/eda_mealtype_demand.png", dpi=150)
    plt.close()

    # Day of week demand
    fig, ax = plt.subplots(figsize=(9, 5))
    day_names = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    day_avg = df_feat.groupby("day_of_week")["total_quantity"].mean()
    ax.bar(day_names, day_avg.values, color="#3498db")
    ax.set_title("Average Demand by Day of Week", fontsize=14, fontweight="bold")
    ax.set_ylabel("Avg Quantity")
    plt.tight_layout()
    plt.savefig(f"{plot_dir}/eda_dayofweek_demand.png", dpi=150)
    plt.close()

    # Weather impact
    fig, ax = plt.subplots(figsize=(8, 5))
    weather_avg = df_feat.groupby("weather_condition")["total_quantity"].mean().sort_values(ascending=False)
    weather_avg.plot(kind="bar", color=["#f39c12", "#95a5a6", "#3498db"], ax=ax)
    ax.set_title("Weather Impact on Demand", fontsize=14, fontweight="bold")
    ax.set_ylabel("Avg Quantity")
    plt.xticks(rotation=0)
    plt.tight_layout()
    plt.savefig(f"{plot_dir}/eda_weather_demand.png", dpi=150)
    plt.close()

    # Promotion impact
    fig, ax = plt.subplots(figsize=(7, 5))
    promo_avg = df_feat.groupby("has_promotion")["total_quantity"].mean()
    ax.bar(["No Promotion", "Promotion Active"], promo_avg.values, color=["#95a5a6", "#e74c3c"])
    ax.set_title("Promotion Impact on Demand", fontsize=14, fontweight="bold")
    ax.set_ylabel("Avg Quantity")
    plt.tight_layout()
    plt.savefig(f"{plot_dir}/eda_promo_demand.png", dpi=150)
    plt.close()

    # Weekend vs Weekday
    fig, ax = plt.subplots(figsize=(7, 5))
    wk_avg = df_feat.groupby("is_weekend")["total_quantity"].mean()
    ax.bar(["Weekday", "Weekend"], wk_avg.values, color=["#3498db", "#e74c3c"])
    ax.set_title("Weekend vs Weekday Demand", fontsize=14, fontweight="bold")
    ax.set_ylabel("Avg Quantity")
    plt.tight_layout()
    plt.savefig(f"{plot_dir}/eda_weekend_demand.png", dpi=150)
    plt.close()

    # Monthly trend
    fig, ax = plt.subplots(figsize=(10, 5))
    monthly = df_feat.groupby("month")["total_quantity"].mean()
    ax.plot(monthly.index, monthly.values, "o-", color="#e74c3c", linewidth=2)
    ax.set_title("Monthly Demand Trend", fontsize=14, fontweight="bold")
    ax.set_xlabel("Month")
    ax.set_ylabel("Avg Quantity")
    ax.set_xticks(range(1, 13))
    plt.tight_layout()
    plt.savefig(f"{plot_dir}/eda_monthly_trend.png", dpi=150)
    plt.close()

    # Top restaurants
    fig, ax = plt.subplots(figsize=(10, 5))
    rest_rev = df_feat.groupby("restaurant_id")["total_revenue"].sum().sort_values(ascending=False).head(15)
    rest_rev.plot(kind="bar", color="#2ecc71", ax=ax)
    ax.set_title("Top 15 Restaurants by Revenue", fontsize=14, fontweight="bold")
    ax.set_ylabel("Total Revenue (₹)")
    plt.tight_layout()
    plt.savefig(f"{plot_dir}/eda_top_restaurants.png", dpi=150)
    plt.close()

    print(f"  7 EDA plots saved to {plot_dir}/")

    # ═══════════════════════════════════════════════════════════
    # PHASE 7: MODEL TRAINING — Baselines + ML
    # ═══════════════════════════════════════════════════════════
    print("\n▶ Phase 7: Model Training")
    feature_cols = get_feature_columns()
    target_col = get_target_column()

    # Chronological split
    df_sorted = df_feat.sort_values("date").reset_index(drop=True)
    split_date = df_sorted["date"].quantile(0.80)
    train_mask = df_sorted["date"] <= split_date
    test_mask = df_sorted["date"] > split_date

    X_train = df_sorted.loc[train_mask, feature_cols]
    y_train = df_sorted.loc[train_mask, target_col]
    X_test = df_sorted.loc[test_mask, feature_cols]
    y_test = df_sorted.loc[test_mask, target_col]

    print(f"  Train: {len(X_train)} | Test: {len(X_test)}")

    all_results = []

    # --- Baselines ---
    test_df = df_sorted[test_mask].copy()
    naive_preds = naive_forecast(test_df)
    seasonal_preds = seasonal_naive_forecast(test_df)
    all_results.append(evaluate_baseline(y_test, naive_preds, "Naive (Yesterday)"))
    all_results.append(evaluate_baseline(y_test, seasonal_preds, "Seasonal Naive (Last Week)"))

    # --- ML Models ---
    models = get_models()
    trained_models = {}

    for name, model in models.items():
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        metrics = evaluate_model(y_test, preds, name)
        all_results.append(metrics)
        trained_models[name] = model
        print(f"  {name}: MAE={metrics['MAE']}, R²={metrics['R2']}, MAPE={metrics['MAPE']}%")

    results_df = pd.DataFrame(all_results)
    results_df.to_csv("reports/model_comparison.csv", index=False)
    print("\n  Model Comparison:")
    print(results_df.to_string(index=False))

    # ═══════════════════════════════════════════════════════════
    # PHASE 8: WALK-FORWARD VALIDATION (XGBoost)
    # ═══════════════════════════════════════════════════════════
    print("\n▶ Phase 8: Walk-Forward Validation (XGBoost)")
    wf_overall, wf_folds = walk_forward_validation(
        df_sorted, feature_cols, target_col,
        lambda: XGBRegressor(n_estimators=400, learning_rate=0.03, max_depth=7,
                             subsample=0.8, colsample_bytree=0.8, random_state=42),
        n_splits=5,
    )
    print(f"  Walk-Forward Aggregate: MAE={wf_overall['MAE']}, R²={wf_overall['R2']}, MAPE={wf_overall['MAPE']}%")
    wf_df = pd.DataFrame(wf_folds + [wf_overall])
    wf_df.to_csv("reports/walk_forward_results.csv", index=False)

    # ═══════════════════════════════════════════════════════════
    # PHASE 9: PREDICTION INTERVALS
    # ═══════════════════════════════════════════════════════════
    print("\n▶ Phase 9: Prediction Intervals (90% confidence)")
    best_model = trained_models["XGBoost"]
    xgb_preds = best_model.predict(X_test)
    lower_q, upper_q = compute_prediction_intervals(y_test.values, xgb_preds, confidence=0.90)
    print(f"  90% Interval: [{lower_q:.1f}, +{upper_q:.1f}] around point estimate")

    # ═══════════════════════════════════════════════════════════
    # PHASE 10: FORECAST ACCURACY BY GROUP
    # ═══════════════════════════════════════════════════════════
    print("\n▶ Phase 10: Forecast Accuracy by Restaurant & Meal Type")
    test_eval = df_sorted[test_mask].copy()
    test_eval["predicted"] = xgb_preds

    acc_by_rest = forecast_accuracy_by_group(test_eval, target_col, "predicted", "restaurant_id")
    acc_by_meal = forecast_accuracy_by_group(test_eval, target_col, "predicted", "meal_type")
    acc_by_rest.to_csv("reports/accuracy_by_restaurant.csv", index=False)
    acc_by_meal.to_csv("reports/accuracy_by_meal.csv", index=False)
    print("  Accuracy by Meal Type:")
    print(acc_by_meal.to_string(index=False))

    # ═══════════════════════════════════════════════════════════
    # PHASE 11: SHAP EXPLAINABILITY
    # ═══════════════════════════════════════════════════════════
    print("\n▶ Phase 11: SHAP Explainability")
    shap_sample = X_test.sample(min(500, len(X_test)), random_state=42)
    shap_values = None

    try:
        explainer = shap.TreeExplainer(best_model)
        shap_values = explainer(shap_sample)
        print("  SHAP values computed using XGBoost TreeExplainer")
    except Exception as e:
        print(f"  XGBoost TreeExplainer note ({e}), using Random Forest TreeExplainer fallback...")
        try:
            explainer = shap.TreeExplainer(trained_models["Random Forest"])
            shap_values = explainer(shap_sample)
            print("  SHAP values computed using Random Forest TreeExplainer fallback")
        except Exception as e2:
            print(f"  SHAP computation note: {e2}")

    if shap_values is not None:
        try:
            plt.figure(figsize=(10, 6))
            shap.summary_plot(shap_values, shap_sample, show=False)
            plt.title("SHAP Feature Impact on Demand Prediction")
            plt.tight_layout()
            plt.savefig(f"{plot_dir}/shap_summary.png", dpi=150, bbox_inches="tight")
            plt.close()

            plt.figure(figsize=(10, 6))
            shap.plots.bar(shap_values, show=False)
            plt.title("SHAP Mean Feature Importance")
            plt.tight_layout()
            plt.savefig(f"{plot_dir}/shap_bar.png", dpi=150, bbox_inches="tight")
            plt.close()
        except Exception as e_plot:
            print(f"  SHAP plotting note: {e_plot}")

    # Feature importance bar (Always generated)
    fig, ax = plt.subplots(figsize=(10, 6))
    imp = pd.Series(best_model.feature_importances_, index=feature_cols).sort_values()
    imp.plot(kind="barh", color="#e74c3c", ax=ax)
    ax.set_title("XGBoost Feature Importances", fontsize=14, fontweight="bold")
    ax.set_xlabel("Importance Score")
    plt.tight_layout()
    plt.savefig(f"{plot_dir}/feature_importance.png", dpi=150)
    plt.close()

    print(f"  Feature importance plots saved to {plot_dir}/")

    # Actual vs Predicted plot
    fig, ax = plt.subplots(figsize=(10, 5))
    plot_n = min(200, len(y_test))
    ax.plot(range(plot_n), y_test.values[:plot_n], label="Actual", alpha=0.8)
    ax.plot(range(plot_n), xgb_preds[:plot_n], label="XGBoost Predicted", alpha=0.8)
    ax.fill_between(range(plot_n),
                     xgb_preds[:plot_n] + lower_q,
                     xgb_preds[:plot_n] + upper_q,
                     alpha=0.2, color="orange", label="90% Prediction Interval")
    ax.set_title("Actual vs Predicted Demand (with 90% Interval)", fontsize=14, fontweight="bold")
    ax.set_xlabel("Observation Index")
    ax.set_ylabel("Total Quantity")
    ax.legend()
    plt.tight_layout()
    plt.savefig(f"{plot_dir}/actual_vs_predicted.png", dpi=150)
    plt.close()

    # ═══════════════════════════════════════════════════════════
    # PHASE 12: SAVE MODEL ARTIFACTS
    # ═══════════════════════════════════════════════════════════
    print("\n▶ Phase 12: Saving Model Artifacts")
    joblib.dump(best_model, "models/demand_model.pkl")
    joblib.dump(trained_models["Random Forest"], "models/random_forest_model.pkl")
    joblib.dump(trained_models["Linear Regression"], "models/linear_regression_model.pkl")

    metadata = {
        "project": "Restaurant Demand Intelligence & Operations Optimization System",
        "author": "Sanman Kadam",
        "model": "XGBoost Regressor",
        "training_date": pd.Timestamp.now().strftime("%Y-%m-%d"),
        "features": feature_cols,
        "feature_count": len(feature_cols),
        "train_rows": len(X_train),
        "test_rows": len(X_test),
        "total_rows": len(df_feat),
        "target_variable": target_col,
        "chronological_split": True,
        "walk_forward_folds": 5,
        "metrics": {r["Model"]: {k: v for k, v in r.items() if k != "Model"} for r in all_results},
        "walk_forward_metrics": wf_overall,
        "prediction_interval_90": {"lower_offset": round(lower_q, 2), "upper_offset": round(upper_q, 2)},
        "data_quality_status": report["overall_status"],
    }
    with open("models/model_metadata.json", "w") as f:
        json.dump(metadata, f, indent=4)
    print("  Models & metadata saved to models/")

    # ═══════════════════════════════════════════════════════════
    # PHASE 13: POWER BI DATA EXPORTS
    # ═══════════════════════════════════════════════════════════
    print("\n▶ Phase 13: Power BI Data Exports")
    export_dir = "dashboard/power_bi_data_exports"

    # dim tables
    dim_rest = df_clean[["restaurant_id", "restaurant_type"]].drop_duplicates().sort_values("restaurant_id")
    dim_rest.to_csv(f"{export_dir}/dim_restaurants.csv", index=False)

    dim_menu = df_clean[["menu_item_name", "key_ingredients_tags", "typical_ingredient_cost", "observed_market_price"]].drop_duplicates("menu_item_name")
    dim_menu.to_csv(f"{export_dir}/dim_menu_items.csv", index=False)

    # fact forecast with predictions
    fact_df = df_sorted.copy()
    all_preds = best_model.predict(df_sorted[feature_cols])
    fact_df["predicted_quantity"] = np.round(all_preds, 1)
    fact_df["forecast_error"] = (fact_df[target_col] - fact_df["predicted_quantity"]).round(1)
    fact_df["demand_level"] = fact_df["predicted_quantity"].apply(categorize_demand)
    fact_df["recommended_staff"] = fact_df["predicted_quantity"].apply(
        lambda x: recommend_staff(x)["recommended_staff"]
    )
    fact_df["date_str"] = fact_df["date"].dt.strftime("%Y-%m-%d")
    fact_df.to_csv(f"{export_dir}/fact_demand_forecast.csv", index=False)

    # Recipe data
    recipe_df = get_recipe_dataframe()
    recipe_df.to_csv(f"{export_dir}/dim_recipes.csv", index=False)

    print(f"  Exported to {export_dir}/")

    # ═══════════════════════════════════════════════════════════
    # PHASE 14: SUMMARY
    # ═══════════════════════════════════════════════════════════
    print("\n" + "=" * 70)
    print("  PIPELINE COMPLETED SUCCESSFULLY")
    print("=" * 70)
    print(f"  Data Quality:           {report['overall_status']}")
    print(f"  Total Records:          {report['rows_processed']:,}")
    print(f"  Aggregate Demand Slots: {len(df_demand):,}")
    print(f"  Feature Columns:        {len(feature_cols)}")
    best_r = [r for r in all_results if r["Model"] == "XGBoost"][0]
    print(f"  XGBoost MAE:            {best_r['MAE']}")
    print(f"  XGBoost R²:             {best_r['R2']}")
    print(f"  XGBoost MAPE:           {best_r['MAPE']}%")
    print(f"  Walk-Forward MAE:       {wf_overall['MAE']}")
    print(f"  Walk-Forward R²:        {wf_overall['R2']}")
    print("=" * 70)


if __name__ == "__main__":
    run_pipeline()
