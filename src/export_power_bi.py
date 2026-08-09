import os
import pandas as pd
import numpy as np
import joblib

def export_power_bi_tables():
    print("=== Generating Power BI Clean Data Exports ===")
    export_dir = "dashboard/power_bi_data_exports"
    os.makedirs(export_dir, exist_ok=True)
    
    # 1. Dimension Tables
    df_raw = pd.read_csv("data/raw/restaurant_sales_data.csv")
    
    # dim_restaurants
    dim_restaurants = df_raw[['restaurant_id', 'restaurant_type']].drop_duplicates().sort_values('restaurant_id')
    dim_restaurants['city'] = 'Mumbai'
    dim_restaurants['seating_capacity'] = 50
    dim_restaurants.to_csv(os.path.join(export_dir, "dim_restaurants.csv"), index=False)
    
    # dim_menu_items
    dim_menu = df_raw[['menu_item_name', 'key_ingredients_tags', 'typical_ingredient_cost', 'observed_market_price']].drop_duplicates('menu_item_name')
    dim_menu.to_csv(os.path.join(export_dir, "dim_menu_items.csv"), index=False)
    
    # 2. Fact Tables
    # fact_orders_cleaned
    orders = pd.read_csv("data/cleaned/orders_cleaned.csv")
    orders.to_csv(os.path.join(export_dir, "fact_orders_cleaned.csv"), index=False)
    
    # fact_daily_demand (with Predictions & Recommendations)
    demand = pd.read_csv("data/cleaned/daily_demand_features.csv")
    
    # Load trained model to add forecast columns
    xgb_model = joblib.load("models/demand_model.pkl")
    preprocessor = joblib.load("models/preprocessor.pkl")
    
    categorical_cols = ["restaurant_type", "meal_type", "weather_condition"]
    numerical_cols = ["has_promotion", "special_event", "day_of_week", "is_weekend", "month", "day", "Lag_1", "Lag_7", "Rolling_7"]
    feature_cols = categorical_cols + numerical_cols
    
    cat_feature_names = preprocessor.named_transformers_['cat'].get_feature_names_out(categorical_cols).tolist()
    all_feature_names = cat_feature_names + numerical_cols
    
    X_processed = pd.DataFrame(preprocessor.transform(demand[feature_cols]), columns=all_feature_names)
    demand['predicted_quantity'] = xgb_model.predict(X_processed).round(1)
    demand['forecast_error'] = (demand['total_quantity'] - demand['predicted_quantity']).round(1)
    
    # Demand Level
    def get_demand_level(q):
        if q < 150:
            return "LOW"
        elif q < 300:
            return "MEDIUM"
        else:
            return "HIGH"
            
    demand['demand_level'] = demand['predicted_quantity'].apply(get_demand_level)
    demand['recommended_staff'] = np.ceil(demand['predicted_quantity'] / 15.0).astype(int)
    demand['estimated_ingredient_kg'] = (demand['predicted_quantity'] * 1.25).round(1)
    
    demand.to_csv(os.path.join(export_dir, "fact_daily_demand_forecast.csv"), index=False)
    print(f"Exported 4 Power BI tables to {export_dir}")

if __name__ == "__main__":
    export_power_bi_tables()
