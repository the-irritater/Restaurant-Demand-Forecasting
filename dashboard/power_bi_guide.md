# Power BI Dashboard Specification & Implementation Guide

This guide details the complete design, data model, DAX measures, layout, and visual configurations for building the **AI-Based Restaurant Demand & Operations Analytics Power BI Dashboard**.

---

## 1. Data Model & Data Import

Import the cleaned CSV datasets from `dashboard/power_bi_data_exports/`:
1. `fact_daily_demand_forecast.csv` (Primary Fact Table)
2. `fact_orders_cleaned.csv` (Line-item Order Transactions)
3. `dim_restaurants.csv` (Restaurant Dimension)
4. `dim_menu_items.csv` (Menu Dimension)

### Star Schema Relationships:
- `dim_restaurants[restaurant_id]` (1) ───< (N) `fact_daily_demand_forecast[restaurant_id]`
- `dim_restaurants[restaurant_id]` (1) ───< (N) `fact_orders_cleaned[restaurant_id]`
- `dim_menu_items[menu_item_name]` (1) ───< (N) `fact_orders_cleaned[menu_item_name]`

---

## 2. Core DAX Measures

```dax
// Total Order Revenue
Total Revenue = SUM(fact_daily_demand_forecast[total_revenue])

// Total Demand Quantity
Total Demand Quantity = SUM(fact_daily_demand_forecast[total_quantity])

// Total Predicted Demand
Total Predicted Quantity = SUM(fact_daily_demand_forecast[predicted_quantity])

// Average Order Value (AOV)
Average Order Value = AVERAGE(fact_orders_cleaned[total_revenue])

// Forecast Error (MAE)
Forecast MAE = AVERAGEA(ABS(fact_daily_demand_forecast[forecast_error]))

// Total Required Staff
Total Recommended Staff = SUM(fact_daily_demand_forecast[recommended_staff])

// Total Ingredient Demand (kg)
Total Ingredient Demand KG = SUM(fact_daily_demand_forecast[estimated_ingredient_kg])
```

---

## 3. Power BI 4-Page Dashboard Structure

---

### Page 1: Executive Overview
* **Target Audience**: C-Suite Executives, Regional Operations Managers
* **KPI Cards (Top Banner)**:
  * `Total Orders` | `Total Revenue` | `Avg Order Value` | `Peak Demand Meal Type` | `Model R² Score (0.37)`
* **Visuals**:
  1. **Line Chart**: Daily Order Volume & Revenue Trend over time (2024–2025).
  2. **Bar Chart**: Top 10 Performing Restaurants by Total Revenue.
  3. **Donut Chart**: Revenue Share by Restaurant Type (Fast Food, Fine Dining, Cafe, Casual Dining).
  4. **Map / Metric Card**: Performance Overview across Cities.
* **Slicers**: Date Range, Restaurant Type, City.

---

### Page 2: Demand Analysis
* **Target Audience**: Regional Analysts, Marketing Managers
* **Visuals**:
  1. **Clustered Bar Chart**: Average Demand Quantity by Meal Type (Breakfast vs Lunch vs Dinner).
  2. **Matrix / Heatmap**: Day of Week vs Meal Type Demand Intensity.
  3. **Bar Chart**: Weather Condition Impact on Order Volumes (Sunny vs Cloudy vs Rainy).
  4. **Clustered Column Chart**: Promotion Active vs No Promotion Sales Lift.
* **Slicers**: Meal Type, Weather Condition, Promotion Active (Yes/No), Is Weekend.

---

### Page 3: Demand Forecast vs Actuals
* **Target Audience**: Machine Learning Engineers, Store Managers
* **Visuals**:
  1. **Dual-Axis Line Chart**: Actual Demand Quantity vs XGBoost Predicted Demand Quantity over time.
  2. **Scatter Plot**: Forecast Error Distribution across Restaurants.
  3. **Card Metrics**: Mean Absolute Error (MAE), RMSE, Forecast Accuracy %.
  4. **Table Visual**: High Variance Days (Days where forecast error exceeded threshold).
* **Slicers**: Date Range, Restaurant ID, Forecast Error Threshold.

---

### Page 4: Operations & Staffing Intelligence
* **Target Audience**: Restaurant Store Managers, Kitchen Managers, Shift Leads
* **Visuals**:
  1. **Gauge Visual**: Capacity Utilization % vs Seating Capacity.
  2. **Column Chart**: Recommended Staff Members per Shift / Meal Type.
  3. **Stacked Bar Chart**: Raw Ingredient Requirement Breakdown (Chicken, Vegetables, Rice, Spices in KG).
  4. **Alert Table**: Understaffing & Overstock Risk Alert Matrix (High demand slots highlighting staffing gap).
* **Slicers**: Restaurant ID, Date Picker, Demand Level (`LOW`, `MEDIUM`, `HIGH`).

---

## 4. Design Guidelines & Styling
- **Theme**: Slate Dark / Corporate Navy Theme
- **Background**: `#1E1E2E`
- **Card Fill**: `#2A2A3C`
- **Primary Text**: `#FFFFFF`
- **Accent Highlight Colors**:
  - High Demand / Alert: `#FF5555`
  - Medium Demand / Forecast: `#FFB86C`
  - Low Demand / Normal: `#50FA7B`
