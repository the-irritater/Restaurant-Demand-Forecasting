# Power BI Dashboard Implementation Specification

| Metadata | Details |
| :--- | :--- |
| **Project Title** | Restaurant Demand Intelligence & Operations Optimization System |
| **Author** | **Sanman Kadam** |
| **Document Purpose** | Technical specification for 4-page Power BI executive dashboard suite |

---

## 1. Data Model and Import

Import the cleaned CSV data exports from `dashboard/power_bi_data_exports/`:
1. `fact_demand_forecast.csv` (Primary Demand Fact Table with Predictions & `split_type`)
2. `fact_orders_cleaned.csv` (Transactional Order Line Items)
3. `dim_restaurants.csv` (Restaurant Location Dimension)
4. `dim_menu_items.csv` (Menu Item Dimension)
5. `dim_recipes.csv` (Recipe to Ingredient Mapping Dimension)

### Star Schema Relationships

- `dim_restaurants[restaurant_id]` (1) ---< (N) `fact_demand_forecast[restaurant_id]`
- `dim_restaurants[restaurant_id]` (1) ---< (N) `fact_orders_cleaned[restaurant_id]`
- `dim_menu_items[menu_item_name]` (1) ---< (N) `fact_orders_cleaned[menu_item_name]`
- `dim_menu_items[menu_item_name]` (1) ---< (N) `dim_recipes[menu_item_name]`

---

## 2. Core DAX Measures (Out-of-Sample Filtering)

```dax
// Total Sales Revenue
Total Revenue = SUM(fact_demand_forecast[total_revenue])

// Total Actual Demand Volume
Total Demand Quantity = SUM(fact_demand_forecast[total_quantity])

// Total Forecasted Demand (Selected Model)
Total Forecast Quantity = SUM(fact_demand_forecast[predicted_quantity])

// Out-of-Sample Forecast Mean Absolute Error (MAE)
Out of Sample MAE = 
CALCULATE(
    AVERAGEA(ABS(fact_demand_forecast[forecast_error])),
    fact_demand_forecast[split_type] = "TEST"
)

// Out-of-Sample Weighted Absolute Percentage Error (WAPE %)
Out of Sample WAPE % = 
VAR AbsError = CALCULATE(SUMX(fact_demand_forecast, ABS(fact_demand_forecast[forecast_error])), fact_demand_forecast[split_type] = "TEST")
VAR ActualDemand = CALCULATE(SUM(fact_demand_forecast[total_quantity]), fact_demand_forecast[split_type] = "TEST")
RETURN DIVIDE(AbsError, ActualDemand, 0) * 100

// Out-of-Sample Forecast Bias %
Out of Sample Bias % = 
VAR ErrorSum = CALCULATE(SUMX(fact_demand_forecast, -fact_demand_forecast[forecast_error]), fact_demand_forecast[split_type] = "TEST")
VAR ActualDemand = CALCULATE(SUM(fact_demand_forecast[total_quantity]), fact_demand_forecast[split_type] = "TEST")
RETURN DIVIDE(ErrorSum, ActualDemand, 0) * 100

// Recommended Staffing Level
Total Recommended Staff = SUM(fact_demand_forecast[recommended_staff])
```

---

## 3. Dashboard Structure

### Page 1: Executive Overview
- **Target Audience**: C-Suite Executives, Regional Directors
- **KPI Cards**: Total Orders, Total Sales Revenue, Average Demand per Shift, Selected Model Name, Out-of-Sample WAPE %.
- **Visuals**:
  1. Line Chart: Daily Sales Revenue and Order Volume Trend.
  2. Bar Chart: Top 10 Restaurant Locations by Total Sales Revenue.
  3. Donut Chart: Revenue Share by Restaurant Type.
- **Slicers**: Date Range, Location Type, City.

### Page 2: Demand Intelligence
- **Target Audience**: Operations Analysts, Marketing Managers
- **Visuals**:
  1. Clustered Column Chart: Demand Volume by Meal Shift (Breakfast, Lunch, Dinner).
  2. Heatmap Matrix: Day of Week vs Meal Shift Demand Intensity.
  3. Bar Chart: Weather Condition Impact on Sales Volume.
  4. Column Chart: Promotion Active vs No Promotion Demand Lift.
- **Slicers**: Meal Shift, Weather Condition, Promotion Active, Weekend Flag.

### Page 3: Forecast Performance & Out-of-Sample Error Analysis
- **Target Audience**: Data Scientists, Inventory Planners
- **Visuals**:
  1. Dual-Axis Line Chart: Actual Demand vs Selected Model Forecast (Filtered to `split_type = TEST`).
  2. Scatter Plot: Forecast Error Variance across Restaurant Locations.
  3. KPI Cards: Out-of-Sample MAE, WAPE %, Bias %, 90% Calibration Coverage %.
  4. Table Visual: Shift-Level Outlier Forecast Error Analysis.
- **Slicers**: Date Range, Restaurant Location, Split Type (`TRAIN` vs `TEST`).

### Page 4: Operations & Resource Optimization
- **Target Audience**: Store Managers, Shift Leads, Kitchen Supervisors
- **Visuals**:
  1. Gauge Visual: Capacity Utilization % vs Location Seating Capacity.
  2. Column Chart: Recommended Staff Count per Shift.
  3. Stacked Bar Chart: Raw Ingredient Procurement Requirements (kg).
  4. Table Visual: Operational Alert Matrix (Understaffing and Stockout Risk).
- **Slicers**: Restaurant Location, Target Date, Demand Level Category.
