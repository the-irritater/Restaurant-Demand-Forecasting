import os
import sqlite3
import pandas as pd
import numpy as np
from sqlalchemy import create_engine

def run_etl():
    print("=== Starting ETL Pipeline ===")
    
    # 1. Load Raw Data
    raw_path = "data/raw/restaurant_sales_data.csv"
    df_raw = pd.read_csv(raw_path)
    print(f"Loaded raw dataset with {len(df_raw)} records.")
    
    # 2. Data Cleaning & Type Conversion
    df_cleaned = df_raw.copy()
    df_cleaned['date'] = pd.to_datetime(df_cleaned['date'], format='mixed')
    df_cleaned['date_str'] = df_cleaned['date'].dt.strftime('%Y-%m-%d')
    
    # Fill missing values if any
    df_cleaned['actual_selling_price'] = df_cleaned['actual_selling_price'].fillna(df_cleaned['actual_selling_price'].median())
    df_cleaned['quantity_sold'] = df_cleaned['quantity_sold'].fillna(1).astype(int)
    df_cleaned['has_promotion'] = df_cleaned['has_promotion'].astype(int)
    df_cleaned['special_event'] = df_cleaned['special_event'].astype(int)
    
    # Total Revenue per order line
    df_cleaned['total_revenue'] = (df_cleaned['actual_selling_price'] * df_cleaned['quantity_sold']).round(2)
    
    # Save cleaned transaction dataset
    os.makedirs("data/cleaned", exist_ok=True)
    df_cleaned.to_csv("data/cleaned/orders_cleaned.csv", index=False)
    print(f"Saved cleaned transactional dataset to data/cleaned/orders_cleaned.csv")
    
    # 3. Aggregate Demand per (restaurant_id, date, meal_type)
    demand_grp = df_cleaned.groupby(['restaurant_id', 'restaurant_type', 'date_str', 'meal_type']).agg(
        total_orders=('quantity_sold', 'count'),
        total_quantity=('quantity_sold', 'sum'),
        total_revenue=('total_revenue', 'sum'),
        avg_price=('actual_selling_price', 'mean'),
        has_promotion=('has_promotion', 'max'),
        special_event=('special_event', 'max'),
        weather_condition=('weather_condition', lambda x: x.mode()[0] if not x.empty else 'Sunny')
    ).reset_index()
    
    demand_grp['date'] = pd.to_datetime(demand_grp['date_str'])
    demand_grp = demand_grp.sort_values(['restaurant_id', 'meal_type', 'date']).reset_index(drop=True)
    
    # Datetime component extraction
    demand_grp['day_of_week'] = demand_grp['date'].dt.dayofweek
    demand_grp['is_weekend'] = (demand_grp['day_of_week'] >= 5).astype(int)
    demand_grp['month'] = demand_grp['date'].dt.month
    demand_grp['year'] = demand_grp['date'].dt.year
    demand_grp['day'] = demand_grp['date'].dt.day
    
    demand_grp.to_csv("data/cleaned/demand_aggregated.csv", index=False)
    print(f"Saved aggregated demand dataset with {len(demand_grp)} aggregate slots to data/cleaned/demand_aggregated.csv")
    
    # 4. Feature Engineering (Lags & Rolling Averages per restaurant & meal_type)
    df_feat = demand_grp.copy()
    
    # Create lag features per restaurant_id and meal_type group
    df_feat['Lag_1'] = df_feat.groupby(['restaurant_id', 'meal_type'])['total_quantity'].shift(1)
    df_feat['Lag_7'] = df_feat.groupby(['restaurant_id', 'meal_type'])['total_quantity'].shift(7)
    df_feat['Rolling_7'] = df_feat.groupby(['restaurant_id', 'meal_type'])['total_quantity'].transform(lambda x: x.shift(1).rolling(7, min_periods=1).mean())
    
    # Fill initial NaNs in lag features using overall median/mean for cold-start safety
    df_feat['Lag_1'] = df_feat['Lag_1'].fillna(df_feat['total_quantity'].median())
    df_feat['Lag_7'] = df_feat['Lag_7'].fillna(df_feat['total_quantity'].median())
    df_feat['Rolling_7'] = df_feat['Rolling_7'].fillna(df_feat['total_quantity'].median())
    
    df_feat.to_csv("data/cleaned/daily_demand_features.csv", index=False)
    print(f"Saved feature-engineered dataset to data/cleaned/daily_demand_features.csv")
    
    # 5. Populate SQLite Database
    db_path = "database/restaurant_demand.db"
    os.makedirs("database", exist_ok=True)
    
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    
    # Execute create_tables.sql
    with open("sql/create_tables.sql", "r") as f:
        sql_ddl = f.read()
    cursor.executescript(sql_ddl)
    conn.commit()
    
    # Insert Restaurants
    restaurants_df = df_cleaned[['restaurant_id', 'restaurant_type']].drop_duplicates()
    restaurants_df['city'] = 'Mumbai'
    restaurants_df['seating_capacity'] = 50
    restaurants_df.to_sql('restaurants', conn, if_exists='append', index=False)
    
    # Insert Menu Items
    menu_df = df_cleaned[['menu_item_name', 'key_ingredients_tags', 'typical_ingredient_cost', 'observed_market_price']].drop_duplicates('menu_item_name')
    menu_df.to_sql('menu_items', conn, if_exists='append', index=False)
    
    # Insert Orders
    orders_db_df = df_cleaned[['date_str', 'restaurant_id', 'menu_item_name', 'meal_type', 'actual_selling_price', 'quantity_sold', 'has_promotion', 'special_event', 'weather_condition', 'total_revenue']].rename(columns={'date_str': 'date'})
    orders_db_df.to_sql('orders', conn, if_exists='append', index=False)
    
    # Insert Daily Demand
    demand_db_df = demand_grp[['date_str', 'restaurant_id', 'restaurant_type', 'meal_type', 'total_orders', 'total_quantity', 'total_revenue', 'avg_price', 'has_promotion', 'special_event', 'weather_condition', 'day_of_week', 'is_weekend', 'month', 'year']].rename(columns={'date_str': 'date'})
    demand_db_df.to_sql('daily_demand', conn, if_exists='append', index=False)
    
    # Execute views.sql
    with open("sql/views.sql", "r") as f:
        sql_views = f.read()
    cursor.executescript(sql_views)
    conn.commit()
    conn.close()
    
    print(f"Populated SQLite database successfully at {db_path}")

if __name__ == "__main__":
    run_etl()
