"""
Master Pipeline — Statistically Sound Zero-Leakage Demand Intelligence Architecture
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

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

warnings.filterwarnings("ignore")

# Add project root to sys.path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data.validator import validate_raw_data, save_quality_report, print_quality_report
from src.data.cleaner import clean_orders, aggregate_demand
from src.features.engineer import (
    create_calendar_grid,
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
    select_best_model_from_cv,
    evaluate_conformal_coverage,
    forecast_accuracy_by_group,
)
from src.operations.staffing import categorize_demand, recommend_staff
from src.operations.inventory import estimate_ingredients_from_demand, calculate_dynamic_menu_mix, get_recipe_dataframe
from src.database.manager import DatabaseManager

from xgboost import XGBRegressor
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
import shap


def run_pipeline():
    print("======================================================================")
    print("RESTAURANT DEMAND INTELLIGENCE — ZERO-LEAKAGE PIPELINE EXECUTION")
    print("======================================================================")

    os.makedirs("data/cleaned", exist_ok=True)
    os.makedirs("data/processed", exist_ok=True)
    os.makedirs("data/features", exist_ok=True)
    os.makedirs("models", exist_ok=True)
    os.makedirs("notebooks/plots", exist_ok=True)
    os.makedirs("reports", exist_ok=True)
    os.makedirs("dashboard/power_bi_data_exports", exist_ok=True)

    # Phase 1: Data Validation
    print("\nPhase 1: Data Loading and Quality Validation")
    df_raw = pd.read_csv("data/raw/restaurant_sales_data.csv")
    report = validate_raw_data(df_raw)
    print_quality_report(report)
    save_quality_report(report, "reports/data_quality_report.json")

    # Phase 2: Data Cleaning
    print("\nPhase 2: Data Cleaning")
    df_clean = clean_orders(df_raw)
    df_clean.to_csv("data/cleaned/orders_cleaned.csv", index=False)
    print(f"Cleaned orders: {len(df_clean)} records saved to data/cleaned/orders_cleaned.csv")

    # Phase 3: Demand Aggregation & Full Calendar Grid Construction
    print("\nPhase 3: Demand Aggregation and Calendar Grid Construction")
    df_demand = aggregate_demand(df_clean)
    df_grid = create_calendar_grid(df_demand)
    df_grid.to_csv("data/processed/demand_aggregated.csv", index=False)
    print(f"Calendar grid demand slots: {len(df_grid)} saved to data/processed/demand_aggregated.csv")

    # Phase 4: Feature Engineering (Calendar-Aware, Zero-Leakage Dropna)
    print("\nPhase 4: Feature Engineering (Calendar-Aware, Zero-Leakage)")
    df_feat = create_datetime_features(df_grid)
    df_feat = create_lag_features(df_feat, drop_initial_lags=True)
    df_feat, encoders = encode_categoricals(df_feat)
    df_feat.to_csv("data/features/demand_features.csv", index=False)
    print(f"Feature dataset (post initial lag period): {len(df_feat)} rows, {len(df_feat.columns)} columns saved to data/features/demand_features.csv")

    joblib.dump(encoders, "models/label_encoders.pkl")

    # Phase 5: SQL Database Population
    print("\nPhase 5: SQL Database Population")
    db = DatabaseManager()
    db.populate_all(df_clean, df_feat)
    print(f"Database tables created: {db.get_table_names()}")

    # Phase 6: Plot Generation
    print("\nPhase 6: Generating EDA Visualizations")
    sns.set_theme(style="whitegrid")
    plot_dir = "notebooks/plots"

    fig, ax = plt.subplots(figsize=(8, 5))
    meal_avg = df_feat.groupby("meal_type")["total_quantity"].mean().sort_values(ascending=False)
    meal_avg.plot(kind="bar", color=["#e74c3c", "#3498db", "#2ecc71"], ax=ax)
    ax.set_title("Average Demand by Meal Type", fontsize=14, fontweight="bold")
    ax.set_ylabel("Average Quantity")
    ax.set_xlabel("Meal Type")
    plt.xticks(rotation=0)
    plt.tight_layout()
    plt.savefig(f"{plot_dir}/eda_mealtype_demand.png", dpi=150)
    plt.close()

    fig, ax = plt.subplots(figsize=(9, 5))
    day_names = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    day_avg = df_feat.groupby("day_of_week")["total_quantity"].mean()
    ax.bar(day_names, day_avg.values, color="#3498db")
    ax.set_title("Average Demand by Day of Week", fontsize=14, fontweight="bold")
    ax.set_ylabel("Average Quantity")
    plt.tight_layout()
    plt.savefig(f"{plot_dir}/eda_dayofweek_demand.png", dpi=150)
    plt.close()

    fig, ax = plt.subplots(figsize=(8, 5))
    weather_avg = df_feat.groupby("weather_condition")["total_quantity"].mean().sort_values(ascending=False)
    weather_avg.plot(kind="bar", color=["#f39c12", "#95a5a6", "#3498db"], ax=ax)
    ax.set_title("Weather Condition Impact on Demand", fontsize=14, fontweight="bold")
    ax.set_ylabel("Average Quantity")
    plt.xticks(rotation=0)
    plt.tight_layout()
    plt.savefig(f"{plot_dir}/eda_weather_demand.png", dpi=150)
    plt.close()

    fig, ax = plt.subplots(figsize=(7, 5))
    promo_avg = df_feat.groupby("has_promotion")["total_quantity"].mean()
    ax.bar(["No Promotion", "Promotion Active"], promo_avg.values, color=["#95a5a6", "#e74c3c"])
    ax.set_title("Promotion Impact on Demand", fontsize=14, fontweight="bold")
    ax.set_ylabel("Average Quantity")
    plt.tight_layout()
    plt.savefig(f"{plot_dir}/eda_promo_demand.png", dpi=150)
    plt.close()

    fig, ax = plt.subplots(figsize=(7, 5))
    wk_avg = df_feat.groupby("is_weekend")["total_quantity"].mean()
    ax.bar(["Weekday", "Weekend"], wk_avg.values, color=["#3498db", "#e74c3c"])
    ax.set_title("Weekend vs Weekday Demand", fontsize=14, fontweight="bold")
    ax.set_ylabel("Average Quantity")
    plt.tight_layout()
    plt.savefig(f"{plot_dir}/eda_weekend_demand.png", dpi=150)
    plt.close()

    fig, ax = plt.subplots(figsize=(10, 5))
    monthly = df_feat.groupby("month")["total_quantity"].mean()
    ax.plot(monthly.index, monthly.values, "o-", color="#e74c3c", linewidth=2)
    ax.set_title("Monthly Demand Trend", fontsize=14, fontweight="bold")
    ax.set_xlabel("Month")
    ax.set_ylabel("Average Quantity")
    ax.set_xticks(range(1, 13))
    plt.tight_layout()
    plt.savefig(f"{plot_dir}/eda_monthly_trend.png", dpi=150)
    plt.close()

    fig, ax = plt.subplots(figsize=(10, 5))
    rest_rev = df_feat.groupby("restaurant_id")["total_revenue"].sum().sort_values(ascending=False).head(15)
    rest_rev.plot(kind="bar", color="#2ecc71", ax=ax)
    ax.set_title("Top 15 Restaurants by Sales Revenue", fontsize=14, fontweight="bold")
    ax.set_ylabel("Total Revenue (₹)")
    plt.tight_layout()
    plt.savefig(f"{plot_dir}/eda_top_restaurants.png", dpi=150)
    plt.close()

    print(f"7 EDA plots saved to {plot_dir}/")

    # Phase 7: Statistically Sound Train/Dev vs Holdout Test Split
    print("\nPhase 7: Chronological Train/Dev vs Holdout Test Split")
    feature_cols = get_feature_columns()
    target_col = get_target_column()

    df_sorted = df_feat.sort_values("date").reset_index(drop=True)
    split_date = df_sorted["date"].quantile(0.80)

    train_dev_mask = df_sorted["date"] <= split_date
    final_test_mask = df_sorted["date"] > split_date

    train_dev_df = df_sorted[train_dev_mask].copy()
    final_test_df = df_sorted[final_test_mask].copy()

    X_train_dev = train_dev_df[feature_cols]
    y_train_dev = train_dev_df[target_col]
    X_test = final_test_df[feature_cols]
    y_test = final_test_df[target_col]

    print(f"Train/Dev dataset: {len(train_dev_df)} records | Final Holdout Test dataset: {len(final_test_df)} records")

    # Phase 8: Strict Walk-Forward Cross-Validation on Train/Dev Data for Model Selection
    print("\nPhase 8: Walk-Forward Cross-Validation on Train/Dev Data (Model Selection)")
    models_dict = get_models()
    cv_results = {}
    calibration_residuals_dict = {}

    for name in models_dict:
        overall, folds, cal_res = walk_forward_validation(
            train_dev_df, feature_cols, target_col,
            lambda name=name: get_models()[name],
            n_splits=5,
        )
        cv_results[name] = overall
        calibration_residuals_dict[name] = cal_res
        print(f"  CV {name}: MAE={overall['MAE']}, R²={overall['R2']}, WAPE={overall['WAPE%']}%, Bias={overall['Bias%']}%")

    # STRICTLY LEAKAGE-FREE MODEL SELECTION ON CV RESULTS
    best_model_name, best_cv_mae = select_best_model_from_cv(cv_results)
    print(f"\n🏆 Objective Model Selection Winner: {best_model_name} (Lowest Train/Dev CV MAE: {best_cv_mae})")

    # Phase 9: Model Refitting on Train/Dev & Single Evaluation on Final Holdout Test Set
    print(f"\nPhase 9: Final Evaluation of Selected Winner ({best_model_name}) on Unseen Holdout Test Set")
    best_model = get_models()[best_model_name]
    best_model.fit(X_train_dev, y_train_dev)
    final_test_preds = best_model.predict(X_test)

    # Evaluate baselines on holdout test set
    all_results = []
    naive_preds = naive_forecast(final_test_df)
    seasonal_preds = seasonal_naive_forecast(final_test_df)
    all_results.append(evaluate_baseline(y_test, naive_preds, "Naive (Yesterday)"))
    all_results.append(evaluate_baseline(y_test, seasonal_preds, "Seasonal Naive (Last Week)"))

    # Evaluate all models on final test set for comparison
    trained_models = {}
    for name, m in models_dict.items():
        m.fit(X_train_dev, y_train_dev)
        preds = m.predict(X_test)
        metrics = evaluate_model(y_test, preds, name)
        all_results.append(metrics)
        trained_models[name] = m

    results_df = pd.DataFrame(all_results)
    results_df.to_csv("reports/model_comparison.csv", index=False)
    print("\nFinal Holdout Test Evaluation Table:")
    print(results_df.to_string(index=False))

    # Phase 10: Empirical Coverage & Calibration Prediction Intervals
    print("\nPhase 10: Out-of-Sample Calibration Prediction Intervals & Coverage")
    cal_residuals = calibration_residuals_dict[best_model_name]
    lower_q, upper_q = compute_prediction_intervals(cal_residuals, confidence=0.90)
    coverage_metrics = evaluate_conformal_coverage(y_test, final_test_preds, lower_q, upper_q)

    print(f"90% Calibration Prediction Interval: [{lower_q:.1f}, +{upper_q:.1f}]")
    print(f"Empirical Coverage on Holdout Test Set: {coverage_metrics['empirical_coverage_pct']}% (Target: 90.0%)")
    print(f"Average Interval Width: {coverage_metrics['average_interval_width']} units")

    # Group accuracy
    test_eval = final_test_df.copy()
    test_eval["predicted"] = final_test_preds
    acc_by_meal = forecast_accuracy_by_group(test_eval, target_col, "predicted", "meal_type")
    acc_by_meal.to_csv("reports/accuracy_by_meal.csv", index=False)

    # Phase 11: SHAP Explainability on Selected Best Model
    print(f"\nPhase 11: SHAP Explainability (Explaining Selected Model: {best_model_name})")
    shap_sample = X_test.sample(min(500, len(X_test)), random_state=42)
    shap_values = None

    try:
        explainer = shap.TreeExplainer(best_model)
        shap_values = explainer(shap_sample)
        print(f"SHAP values computed using {best_model_name} TreeExplainer")
    except Exception as e:
        print(f"{best_model_name} TreeExplainer note ({e}), using Random Forest TreeExplainer fallback...")
        try:
            explainer = shap.TreeExplainer(trained_models["Random Forest"])
            shap_values = explainer(shap_sample)
        except Exception as e2:
            print(f"SHAP note: {e2}")

    if shap_values is not None:
        try:
            plt.figure(figsize=(10, 6))
            shap.summary_plot(shap_values, shap_sample, show=False)
            plt.title(f"SHAP Feature Impact ({best_model_name})")
            plt.tight_layout()
            plt.savefig(f"{plot_dir}/shap_summary.png", dpi=150, bbox_inches="tight")
            plt.close()

            plt.figure(figsize=(10, 6))
            shap.plots.bar(shap_values, show=False)
            plt.title(f"SHAP Feature Importance ({best_model_name})")
            plt.tight_layout()
            plt.savefig(f"{plot_dir}/shap_bar.png", dpi=150, bbox_inches="tight")
            plt.close()
        except Exception as e_plot:
            print(f"SHAP plotting note: {e_plot}")

    fig, ax = plt.subplots(figsize=(10, 6))
    if hasattr(best_model, "feature_importances_"):
        imp = pd.Series(best_model.feature_importances_, index=feature_cols).sort_values()
    else:
        imp = pd.Series(np.abs(best_model.coef_), index=feature_cols).sort_values()
    imp.plot(kind="barh", color="#e74c3c", ax=ax)
    ax.set_title(f"{best_model_name} Feature Importances", fontsize=14, fontweight="bold")
    ax.set_xlabel("Importance Score")
    plt.tight_layout()
    plt.savefig(f"{plot_dir}/feature_importance.png", dpi=150)
    plt.close()

    fig, ax = plt.subplots(figsize=(10, 5))
    plot_n = min(200, len(y_test))
    ax.plot(range(plot_n), y_test.values[:plot_n], label="Actual Demand", alpha=0.8)
    ax.plot(range(plot_n), final_test_preds[:plot_n], label=f"{best_model_name} Predicted", alpha=0.8)
    ax.fill_between(range(plot_n),
                     final_test_preds[:plot_n] + lower_q,
                     final_test_preds[:plot_n] + upper_q,
                     alpha=0.2, color="orange", label="90% Calibration Prediction Interval")
    ax.set_title(f"Actual vs Predicted Demand ({best_model_name} with 90% Interval)", fontsize=14, fontweight="bold")
    ax.set_xlabel("Observation Index")
    ax.set_ylabel("Total Quantity")
    ax.legend()
    plt.tight_layout()
    plt.savefig(f"{plot_dir}/actual_vs_predicted.png", dpi=150)
    plt.close()

    # Phase 12: Model Serialization
    print("\nPhase 12: Saving Model Artifacts")
    joblib.dump(best_model, "models/demand_model.pkl")
    joblib.dump(trained_models["Random Forest"], "models/random_forest_model.pkl")
    joblib.dump(trained_models["Linear Regression"], "models/linear_regression_model.pkl")
    joblib.dump(trained_models["XGBoost"], "models/xgboost_model.pkl")

    best_test_metrics = [r for r in all_results if r["Model"] == best_model_name][0]
    best_cv_metrics = cv_results[best_model_name]

    metadata = {
        "project": "Restaurant Demand Intelligence & Operations Optimization System",
        "author": "Sanman Kadam",
        "model": best_model_name,
        "selected_by": "Lowest 5-Fold Walk-Forward CV MAE on Train/Dev Data",
        "training_date": pd.Timestamp.now().strftime("%Y-%m-%d"),
        "features": feature_cols,
        "feature_count": len(feature_cols),
        "train_rows": len(X_train_dev),
        "test_rows": len(X_test),
        "total_rows": len(df_feat),
        "target_variable": target_col,
        "chronological_split": True,
        "walk_forward_folds": 5,
        "metrics": {r["Model"]: {k: v for k, v in r.items() if k != "Model"} for r in all_results},
        "walk_forward_cv_metrics": best_cv_metrics,
        "prediction_interval_90": {
            "lower_offset": round(lower_q, 2),
            "upper_offset": round(upper_q, 2),
            "target_coverage_pct": 90.0,
            "empirical_coverage_pct": coverage_metrics["empirical_coverage_pct"],
            "average_interval_width": coverage_metrics["average_interval_width"],
        },
        "data_quality_status": report["overall_status"],
    }
    with open("models/model_metadata.json", "w") as f:
        json.dump(metadata, f, indent=4)
    print(f"Selected model ({best_model_name}) and metadata saved to models/")

    # Phase 13: Power BI Data Exports (Single Source of Truth)
    print("\nPhase 13: Power BI Data Exports (Single Source of Truth)")
    export_dir = "dashboard/power_bi_data_exports"

    dim_rest = df_clean[["restaurant_id", "restaurant_type"]].drop_duplicates().sort_values("restaurant_id")
    dim_rest.to_csv(f"{export_dir}/dim_restaurants.csv", index=False)

    dim_menu = df_clean[["menu_item_name", "key_ingredients_tags", "typical_ingredient_cost", "observed_market_price"]].drop_duplicates("menu_item_name")
    dim_menu.to_csv(f"{export_dir}/dim_menu_items.csv", index=False)

    fact_df = df_sorted.copy()
    fact_df["split_type"] = np.where(fact_df["date"] <= split_date, "TRAIN", "TEST")
    all_preds = best_model.predict(df_sorted[feature_cols])
    fact_df["predicted_quantity"] = np.round(all_preds, 1)

    fact_df["forecast_error"] = np.where(
        fact_df["split_type"] == "TEST",
        (fact_df[target_col] - fact_df["predicted_quantity"]).round(1),
        np.nan
    )
    fact_df["demand_level"] = fact_df["predicted_quantity"].apply(categorize_demand)
    fact_df["recommended_staff"] = fact_df["predicted_quantity"].apply(
        lambda x: recommend_staff(x)["recommended_staff"]
    )
    fact_df["date_str"] = fact_df["date"].dt.strftime("%Y-%m-%d")
    fact_df.to_csv(f"{export_dir}/fact_demand_forecast.csv", index=False)

    recipe_df = get_recipe_dataframe()
    recipe_df.to_csv(f"{export_dir}/dim_recipes.csv", index=False)

    print(f"Data exported to {export_dir}/")

    print("\n======================================================================")
    print("ZERO-LEAKAGE PIPELINE EXECUTION COMPLETED SUCCESSFULLY")
    print("======================================================================")
    print(f"Data Quality:           {report['overall_status']}")
    print(f"Total Order Records:    {report['rows_processed']:,}")
    print(f"Calendar Demand Slots:  {len(df_feat):,}")
    print(f"CV Winner Model:        {best_model_name}")
    print(f"Train/Dev CV MAE:       {best_cv_metrics['MAE']}")
    print(f"Train/Dev CV WAPE:      {best_cv_metrics['WAPE%']}%")
    print(f"Final Holdout Test MAE: {best_test_metrics['MAE']}")
    print(f"Final Holdout Test R²:  {best_test_metrics['R2']}")
    print(f"Final Holdout Test WAPE:{best_test_metrics['WAPE%']}%")
    print(f"Empirical 90% Coverage: {coverage_metrics['empirical_coverage_pct']}%")
    print("======================================================================")


if __name__ == "__main__":
    run_pipeline()
