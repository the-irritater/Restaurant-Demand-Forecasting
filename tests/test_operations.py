"""Unit tests for operational modules (staffing & inventory)."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import unittest
import numpy as np
import pandas as pd
from src.operations.staffing import categorize_demand, recommend_staff, staffing_risk_assessment
from src.operations.inventory import estimate_aggregate_ingredients, get_recipe_dataframe, RECIPE_DB


class TestStaffing(unittest.TestCase):
    def test_demand_categories(self):
        self.assertEqual(categorize_demand(100), "LOW")
        self.assertEqual(categorize_demand(300), "MEDIUM")
        self.assertEqual(categorize_demand(500), "HIGH")
        self.assertEqual(categorize_demand(800), "VERY HIGH")

    def test_staff_rounds_up(self):
        rec = recommend_staff(51, staff_capacity=50)
        self.assertGreaterEqual(rec["base_staff"], 2)

    def test_staff_minimum_one(self):
        rec = recommend_staff(1)
        self.assertGreaterEqual(rec["recommended_staff"], 1)

    def test_staff_safety_buffer_added(self):
        rec = recommend_staff(500, staff_capacity=50, safety_factor_pct=10)
        self.assertGreater(rec["recommended_staff"], rec["base_staff"])

    def test_risk_assessment(self):
        result = staffing_risk_assessment(recommended=10, available=7)
        self.assertEqual(result["status"], "CRITICAL")
        self.assertEqual(result["gap"], 3)

        result2 = staffing_risk_assessment(recommended=5, available=5)
        self.assertEqual(result2["status"], "OPTIMAL")

        result3 = staffing_risk_assessment(recommended=5, available=8)
        self.assertEqual(result3["status"], "OVERSTAFFED")


class TestInventory(unittest.TestCase):
    def test_recipe_db_has_all_items(self):
        self.assertEqual(len(RECIPE_DB), 14)

    def test_recipe_dataframe(self):
        df = get_recipe_dataframe()
        self.assertGreater(len(df), 0)
        self.assertIn("menu_item_name", df.columns)
        self.assertIn("ingredient", df.columns)
        self.assertIn("qty_per_order_kg", df.columns)

    def test_ingredient_requirements_positive(self):
        result = estimate_aggregate_ingredients(500, safety_stock_pct=10)
        self.assertGreater(len(result), 0)
        self.assertTrue((result["total_required_kg"] > 0).all())

    def test_safety_stock_applied(self):
        result = estimate_aggregate_ingredients(500, safety_stock_pct=10)
        self.assertTrue((result["safety_stock_kg"] > 0).all())
        # Total should be > required
        self.assertTrue((result["total_required_kg"] >= result["required_kg"]).all())

    def test_purchase_qty_never_negative(self):
        result = estimate_aggregate_ingredients(500, safety_stock_pct=10)
        self.assertTrue((result["purchase_qty_kg"] >= 0).all())


if __name__ == "__main__":
    unittest.main()
