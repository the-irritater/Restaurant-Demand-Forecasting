"""Unit tests for data cleaning and validation."""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pandas as pd
import numpy as np
import unittest
from src.data.validator import validate_raw_data
from src.data.cleaner import clean_orders, aggregate_demand


class TestDataValidation(unittest.TestCase):
    def setUp(self):
        self.df = pd.DataFrame({
            "date": ["1/1/2024", "1/1/2024", "1/2/2024"],
            "restaurant_id": [1, 2, 1],
            "restaurant_type": ["Cafe", "Cafe", "Cafe"],
            "menu_item_name": ["Chicken Rice", "Nasi Lemak", "Chicken Rice"],
            "meal_type": ["Lunch", "Dinner", "Lunch"],
            "key_ingredients_tags": ["rice, chicken", "rice, coconut", "rice, chicken"],
            "typical_ingredient_cost": [5.0, 4.0, 5.0],
            "observed_market_price": [10.0, 8.0, 10.0],
            "actual_selling_price": [12.0, 9.0, 12.0],
            "quantity_sold": [100, 50, 120],
            "has_promotion": [True, False, True],
            "special_event": [False, False, False],
            "weather_condition": ["Sunny", "Rainy", "Cloudy"],
        })

    def test_validation_report_structure(self):
        report = validate_raw_data(self.df)
        self.assertIn("rows_processed", report)
        self.assertIn("quality_gates", report)
        self.assertIn("overall_status", report)
        self.assertEqual(report["rows_processed"], 3)

    def test_no_duplicates_passes(self):
        report = validate_raw_data(self.df)
        self.assertEqual(report["duplicate_rows"], 0)
        self.assertEqual(report["quality_gates"]["no_duplicates"], "PASS")

    def test_negative_quantity_detection(self):
        self.df.loc[0, "quantity_sold"] = -10
        report = validate_raw_data(self.df)
        self.assertEqual(report["negative_quantities"], 1)
        self.assertEqual(report["quality_gates"]["no_negative_qty"], "FAIL")


class TestDataCleaning(unittest.TestCase):
    def setUp(self):
        self.df = pd.DataFrame({
            "date": ["1/1/2024", "1/1/2024"],
            "restaurant_id": [1, 1],
            "restaurant_type": ["Cafe", "Cafe"],
            "menu_item_name": ["A", "B"],
            "meal_type": ["Lunch", "Lunch"],
            "key_ingredients_tags": ["x", "y"],
            "typical_ingredient_cost": [5.0, 4.0],
            "observed_market_price": [10.0, 8.0],
            "actual_selling_price": [12.0, 9.0],
            "quantity_sold": [100, 50],
            "has_promotion": [True, False],
            "special_event": [False, False],
            "weather_condition": ["Sunny", "Rainy"],
        })

    def test_revenue_calculation(self):
        cleaned = clean_orders(self.df)
        self.assertIn("total_revenue", cleaned.columns)
        self.assertEqual(cleaned.loc[0, "total_revenue"], 1200.0)  # 12 * 100
        self.assertEqual(cleaned.loc[1, "total_revenue"], 450.0)  # 9 * 50

    def test_date_conversion(self):
        cleaned = clean_orders(self.df)
        self.assertTrue(pd.api.types.is_datetime64_any_dtype(cleaned["date"]))

    def test_boolean_to_int(self):
        cleaned = clean_orders(self.df)
        self.assertTrue(cleaned["has_promotion"].dtype in [np.int64, np.int32, int])


class TestDemandAggregation(unittest.TestCase):
    def test_aggregation(self):
        df = pd.DataFrame({
            "date": pd.to_datetime(["2024-01-01"] * 3),
            "restaurant_id": [1, 1, 1],
            "restaurant_type": ["Cafe", "Cafe", "Cafe"],
            "menu_item_name": ["A", "B", "C"],
            "meal_type": ["Lunch", "Lunch", "Lunch"],
            "actual_selling_price": [10.0, 20.0, 15.0],
            "typical_ingredient_cost": [5.0, 10.0, 7.0],
            "quantity_sold": [100, 200, 150],
            "total_revenue": [1000.0, 4000.0, 2250.0],
            "has_promotion": [0, 0, 1],
            "special_event": [0, 0, 0],
            "weather_condition": ["Sunny", "Sunny", "Sunny"],
        })
        demand = aggregate_demand(df)
        self.assertEqual(len(demand), 1)
        self.assertEqual(demand.iloc[0]["total_orders"], 3)
        self.assertEqual(demand.iloc[0]["total_quantity"], 450)


if __name__ == "__main__":
    unittest.main()
