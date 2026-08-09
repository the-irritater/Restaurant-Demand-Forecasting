"""Unit tests for feature engineering, temporal anti-leakage, and inference feature service."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pandas as pd
import numpy as np
import unittest
from src.features.engineer import (
    create_datetime_features,
    create_lag_features,
    get_feature_columns,
    build_inference_features,
)
from src.models.trainer import select_best_model_from_cv, evaluate_conformal_coverage


class TestDatetimeFeatures(unittest.TestCase):
    def setUp(self):
        self.df = pd.DataFrame({
            "date": pd.date_range("2024-01-01", periods=60, freq="D"),
            "restaurant_id": [1] * 60,
            "meal_type": ["Lunch"] * 60,
            "total_quantity": list(range(100, 160)),
        })

    def test_datetime_columns_created(self):
        result = create_datetime_features(self.df)
        expected = ["day_of_week", "day_of_month", "week_of_year", "month", "quarter", "year", "is_weekend", "is_month_start", "is_month_end"]
        for col in expected:
            self.assertIn(col, result.columns)

    def test_weekend_flag(self):
        result = create_datetime_features(self.df)
        sat_rows = result[result["date"] == "2024-01-06"]
        if len(sat_rows) > 0:
            self.assertEqual(sat_rows.iloc[0]["is_weekend"], 1)

    def test_month_start(self):
        result = create_datetime_features(self.df)
        jan1 = result[result["date"] == "2024-01-01"]
        self.assertEqual(jan1.iloc[0]["is_month_start"], 1)


class TestLagFeatures(unittest.TestCase):
    def setUp(self):
        dates = pd.date_range("2024-01-01", periods=60, freq="D")
        self.df = pd.DataFrame({
            "date": dates,
            "restaurant_id": [1] * 60,
            "meal_type": ["Lunch"] * 60,
            "total_quantity": list(range(100, 160)),
        })

    def test_lag1_without_drop(self):
        result = create_lag_features(self.df, drop_initial_lags=False)
        self.assertEqual(result.iloc[1]["Lag_1"], 100)

    def test_lag7_without_drop(self):
        result = create_lag_features(self.df, drop_initial_lags=False)
        self.assertEqual(result.iloc[7]["Lag_7"], 100)

    def test_feature_columns_count(self):
        self.assertEqual(len(get_feature_columns()), 20)

    def test_zero_data_leakage(self):
        """
        Anti-Leakage Verification:
        Mutating future target values MUST NOT alter historical past lag/rolling feature values.
        """
        original_features = create_lag_features(self.df, drop_initial_lags=False)

        # Mutate future observations (days 45-60)
        df_future_mutated = self.df.copy()
        df_future_mutated.loc[45:, "total_quantity"] *= 100

        mutated_features = create_lag_features(df_future_mutated, drop_initial_lags=False)

        # Verify historical features for past days (0 to 44) remain strictly identical
        past_orig = original_features.loc[0:44, ["Lag_1", "Lag_7", "Rolling_7"]]
        past_mut = mutated_features.loc[0:44, ["Lag_1", "Lag_7", "Rolling_7"]]

        pd.testing.assert_frame_equal(past_orig, past_mut)

    def test_inference_feature_service(self):
        """Test build_inference_features returns exactly 20 feature columns in correct format."""
        infer_df = build_inference_features(
            restaurant_id=1,
            restaurant_type="Cafe",
            meal_type="Lunch",
            target_date="2024-02-15",
            weather_condition="Sunny",
            has_promotion=1,
            special_event=0
        )
        self.assertEqual(len(infer_df), 1)
        self.assertEqual(len(infer_df.columns), 20)
        for col in get_feature_columns():
            self.assertIn(col, infer_df.columns)


class TestModelSelectionAndCoverage(unittest.TestCase):
    def test_cv_model_selection_winner(self):
        """Test that model selection correctly picks the model with lowest MAE/WAPE."""
        cv_results = {
            "Linear Regression": {"MAE": 55.0, "WAPE%": 105.0},
            "Random Forest": {"MAE": 49.0, "WAPE%": 96.0},
            "XGBoost": {"MAE": 50.0, "WAPE%": 98.0},
        }
        winner, mae = select_best_model_from_cv(cv_results)
        self.assertEqual(winner, "Random Forest")
        self.assertEqual(mae, 49.0)

    def test_conformal_coverage_calculation(self):
        """Test prediction interval coverage calculation."""
        y_true = np.array([100, 200, 300, 400, 500])
        y_pred = np.array([105, 195, 310, 390, 505])
        coverage = evaluate_conformal_coverage(y_true, y_pred, lower_offset=-20, upper_offset=+20)
        self.assertEqual(coverage["empirical_coverage_pct"], 100.0)


if __name__ == "__main__":
    unittest.main()
