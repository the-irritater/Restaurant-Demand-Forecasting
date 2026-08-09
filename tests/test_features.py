"""Unit tests for feature engineering."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pandas as pd
import numpy as np
import unittest
from src.features.engineer import create_datetime_features, create_lag_features, get_feature_columns


class TestDatetimeFeatures(unittest.TestCase):
    def setUp(self):
        self.df = pd.DataFrame({
            "date": pd.date_range("2024-01-01", periods=30, freq="D"),
            "restaurant_id": [1] * 30,
            "meal_type": ["Lunch"] * 30,
            "total_quantity": np.random.randint(50, 500, 30),
        })

    def test_datetime_columns_created(self):
        result = create_datetime_features(self.df)
        expected = ["day_of_week", "day_of_month", "week_of_year", "month", "quarter", "year", "is_weekend", "is_month_start", "is_month_end"]
        for col in expected:
            self.assertIn(col, result.columns)

    def test_weekend_flag(self):
        result = create_datetime_features(self.df)
        # Jan 6, 2024 is Saturday
        sat_rows = result[result["date"] == "2024-01-06"]
        if len(sat_rows) > 0:
            self.assertEqual(sat_rows.iloc[0]["is_weekend"], 1)

    def test_month_start(self):
        result = create_datetime_features(self.df)
        jan1 = result[result["date"] == "2024-01-01"]
        self.assertEqual(jan1.iloc[0]["is_month_start"], 1)


class TestLagFeatures(unittest.TestCase):
    def setUp(self):
        dates = pd.date_range("2024-01-01", periods=30, freq="D")
        self.df = pd.DataFrame({
            "date": dates,
            "restaurant_id": [1] * 30,
            "meal_type": ["Lunch"] * 30,
            "total_quantity": list(range(100, 130)),
        })

    def test_lag1_uses_shift(self):
        result = create_lag_features(self.df)
        # Row index 1 should have Lag_1 = row 0's value (100)
        self.assertEqual(result.iloc[1]["Lag_1"], 100)

    def test_lag7_correct(self):
        result = create_lag_features(self.df)
        # Row index 7 should have Lag_7 = row 0's value (100)
        self.assertEqual(result.iloc[7]["Lag_7"], 100)

    def test_feature_columns_count(self):
        self.assertEqual(len(get_feature_columns()), 20)


if __name__ == "__main__":
    unittest.main()
