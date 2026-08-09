"""
Recipe-Based Inventory Intelligence & Dynamic Menu Demand Engine
Restaurant Demand Intelligence & Operations Optimization System
Author: Sanman Kadam
"""

import pandas as pd
import numpy as np


# ── Recipe Database (BOM: Bill of Materials) ─────────────────────

RECIPE_DB = {
    "Chicken Rice": [
        {"ingredient": "Rice", "qty_kg": 0.25, "category": "Grains"},
        {"ingredient": "Chicken", "qty_kg": 0.20, "category": "Protein"},
        {"ingredient": "Ginger & Garlic", "qty_kg": 0.02, "category": "Spices"},
        {"ingredient": "Chili Sauce", "qty_kg": 0.02, "category": "Condiments"},
    ],
    "Nasi Lemak": [
        {"ingredient": "Rice", "qty_kg": 0.25, "category": "Grains"},
        {"ingredient": "Coconut Milk", "qty_kg": 0.10, "category": "Dairy & Oils"},
        {"ingredient": "Anchovies", "qty_kg": 0.05, "category": "Protein"},
        {"ingredient": "Eggs", "qty_kg": 0.06, "category": "Protein"},
        {"ingredient": "Peanuts", "qty_kg": 0.03, "category": "Dry Goods"},
        {"ingredient": "Sambal", "qty_kg": 0.03, "category": "Condiments"},
    ],
    "Tandoori Chicken": [
        {"ingredient": "Chicken", "qty_kg": 0.30, "category": "Protein"},
        {"ingredient": "Yogurt", "qty_kg": 0.05, "category": "Dairy & Oils"},
        {"ingredient": "Tandoori Masala", "qty_kg": 0.03, "category": "Spices"},
        {"ingredient": "Ginger & Garlic", "qty_kg": 0.02, "category": "Spices"},
    ],
    "Laksa": [
        {"ingredient": "Rice Noodles", "qty_kg": 0.20, "category": "Grains"},
        {"ingredient": "Prawns", "qty_kg": 0.12, "category": "Protein"},
        {"ingredient": "Coconut Milk", "qty_kg": 0.10, "category": "Dairy & Oils"},
        {"ingredient": "Fish Broth", "qty_kg": 0.15, "category": "Protein"},
        {"ingredient": "Spices", "qty_kg": 0.03, "category": "Spices"},
    ],
    "Spaghetti Carbonara": [
        {"ingredient": "Pasta", "qty_kg": 0.20, "category": "Grains"},
        {"ingredient": "Eggs", "qty_kg": 0.06, "category": "Protein"},
        {"ingredient": "Cheese", "qty_kg": 0.05, "category": "Dairy & Oils"},
        {"ingredient": "Beef Bacon", "qty_kg": 0.08, "category": "Protein"},
        {"ingredient": "Black Pepper", "qty_kg": 0.01, "category": "Spices"},
    ],
    "Beef Rendang": [
        {"ingredient": "Beef", "qty_kg": 0.25, "category": "Protein"},
        {"ingredient": "Coconut Milk", "qty_kg": 0.15, "category": "Dairy & Oils"},
        {"ingredient": "Spices", "qty_kg": 0.04, "category": "Spices"},
        {"ingredient": "Lemongrass", "qty_kg": 0.02, "category": "Herbs"},
    ],
    "Roti Canai": [
        {"ingredient": "Flour", "qty_kg": 0.15, "category": "Grains"},
        {"ingredient": "Ghee", "qty_kg": 0.03, "category": "Dairy & Oils"},
        {"ingredient": "Eggs", "qty_kg": 0.06, "category": "Protein"},
        {"ingredient": "Curry", "qty_kg": 0.05, "category": "Condiments"},
    ],
    "Char Kway Teow": [
        {"ingredient": "Rice Noodles", "qty_kg": 0.20, "category": "Grains"},
        {"ingredient": "Prawns", "qty_kg": 0.10, "category": "Protein"},
        {"ingredient": "Bean Sprouts", "qty_kg": 0.05, "category": "Vegetables"},
        {"ingredient": "Soy Sauce", "qty_kg": 0.02, "category": "Condiments"},
        {"ingredient": "Eggs", "qty_kg": 0.06, "category": "Protein"},
    ],
    "Chicken Chop": [
        {"ingredient": "Chicken", "qty_kg": 0.25, "category": "Protein"},
        {"ingredient": "Fries (Potato)", "qty_kg": 0.12, "category": "Vegetables"},
        {"ingredient": "Black Pepper Sauce", "qty_kg": 0.03, "category": "Condiments"},
        {"ingredient": "Coleslaw", "qty_kg": 0.05, "category": "Vegetables"},
    ],
    "Mushroom Soup": [
        {"ingredient": "Mushrooms", "qty_kg": 0.15, "category": "Vegetables"},
        {"ingredient": "Cream", "qty_kg": 0.10, "category": "Dairy & Oils"},
        {"ingredient": "Butter", "qty_kg": 0.02, "category": "Dairy & Oils"},
        {"ingredient": "Flour", "qty_kg": 0.02, "category": "Grains"},
    ],
    "Cendol": [
        {"ingredient": "Rice Flour Jelly", "qty_kg": 0.10, "category": "Grains"},
        {"ingredient": "Coconut Milk", "qty_kg": 0.10, "category": "Dairy & Oils"},
        {"ingredient": "Palm Sugar", "qty_kg": 0.05, "category": "Dry Goods"},
        {"ingredient": "Red Beans", "qty_kg": 0.03, "category": "Dry Goods"},
    ],
    "Kaya Toast Set": [
        {"ingredient": "Bread", "qty_kg": 0.10, "category": "Grains"},
        {"ingredient": "Kaya", "qty_kg": 0.03, "category": "Condiments"},
        {"ingredient": "Butter", "qty_kg": 0.02, "category": "Dairy & Oils"},
        {"ingredient": "Eggs", "qty_kg": 0.06, "category": "Protein"},
    ],
    "Teh Tarik": [
        {"ingredient": "Tea Leaves", "qty_kg": 0.01, "category": "Dry Goods"},
        {"ingredient": "Condensed Milk", "qty_kg": 0.03, "category": "Dairy & Oils"},
        {"ingredient": "Evaporated Milk", "qty_kg": 0.02, "category": "Dairy & Oils"},
    ],
    "Iced Lemon Tea": [
        {"ingredient": "Tea Leaves", "qty_kg": 0.01, "category": "Dry Goods"},
        {"ingredient": "Lemon", "qty_kg": 0.02, "category": "Vegetables"},
        {"ingredient": "Sugar", "qty_kg": 0.02, "category": "Dry Goods"},
    ],
}


def get_recipe_dataframe() -> pd.DataFrame:
    """Convert RECIPE_DB dict into a flat DataFrame."""
    rows = []
    for item, ingredients in RECIPE_DB.items():
        for ing in ingredients:
            rows.append({
                "menu_item_name": item,
                "ingredient": ing["ingredient"],
                "qty_per_order_kg": ing["qty_kg"],
                "ingredient_category": ing["category"],
            })
    return pd.DataFrame(rows)


def calculate_dynamic_menu_mix(df_orders: pd.DataFrame, restaurant_id: int = None, meal_type: str = None) -> dict:
    """
    Calculate dynamic menu item sales proportion mix from historical order data.
    Allows location- and meal-specific proportion calculation.
    """
    df = df_orders.copy()
    if restaurant_id is not None and "restaurant_id" in df.columns:
        df_filtered = df[df["restaurant_id"] == restaurant_id]
        if not df_filtered.empty:
            df = df_filtered

    if meal_type is not None and "meal_type" in df.columns:
        df_filtered = df[df["meal_type"] == meal_type]
        if not df_filtered.empty:
            df = df_filtered

    if "menu_item_name" not in df.columns or "quantity_sold" not in df.columns:
        # Fallback to equal proportions if columns missing
        n_items = len(RECIPE_DB)
        return {item: 1.0 / n_items for item in RECIPE_DB.keys()}

    item_totals = df.groupby("menu_item_name")["quantity_sold"].sum()
    total_qty = item_totals.sum()

    if total_qty == 0:
        n_items = len(RECIPE_DB)
        return {item: 1.0 / n_items for item in RECIPE_DB.keys()}

    menu_mix = (item_totals / total_qty).to_dict()

    # Ensure all recipe items are in dict
    for item in RECIPE_DB.keys():
        if item not in menu_mix:
            menu_mix[item] = 0.01

    # Re-normalize
    tot = sum(menu_mix.values())
    return {k: v / tot for k, v in menu_mix.items()}


def calculate_ingredient_requirements(
    menu_item_demand: pd.DataFrame,
    safety_stock_pct: float = 10.0,
    current_stock: dict = None,
) -> pd.DataFrame:
    """Calculate ingredient requirements from predicted menu item demand."""
    if current_stock is None:
        current_stock = {}

    recipe_df = get_recipe_dataframe()
    merged = menu_item_demand.merge(recipe_df, on="menu_item_name", how="left")
    merged["required_kg"] = (merged["forecasted_orders"] * merged["qty_per_order_kg"]).round(2)

    agg = (
        merged.groupby(["ingredient", "ingredient_category"])["required_kg"]
        .sum()
        .reset_index()
    )

    agg["safety_stock_kg"] = (agg["required_kg"] * safety_stock_pct / 100).round(2)
    agg["total_required_kg"] = (agg["required_kg"] + agg["safety_stock_kg"]).round(2)
    agg["current_stock_kg"] = agg["ingredient"].map(current_stock).fillna(0).round(2)
    agg["purchase_qty_kg"] = np.maximum(0, agg["total_required_kg"] - agg["current_stock_kg"]).round(2)

    return agg.sort_values("total_required_kg", ascending=False).reset_index(drop=True)


def estimate_ingredients_from_demand(
    predicted_total_qty: float,
    menu_mix: dict = None,
    safety_stock_pct: float = 10.0,
    current_stock: dict = None,
) -> pd.DataFrame:
    """
    Estimate ingredient requirements using dynamic menu mix proportions.
    """
    if menu_mix is None:
        # Default mix if not supplied
        menu_mix = {
            "Chicken Rice": 0.14, "Nasi Lemak": 0.12, "Laksa": 0.09,
            "Char Kway Teow": 0.08, "Tandoori Chicken": 0.08,
            "Spaghetti Carbonara": 0.07, "Roti Canai": 0.07,
            "Beef Rendang": 0.06, "Chicken Chop": 0.06,
            "Kaya Toast Set": 0.06, "Mushroom Soup": 0.05,
            "Teh Tarik": 0.05, "Iced Lemon Tea": 0.04, "Cendol": 0.03
        }

    total_mix = sum(menu_mix.values())
    norm_mix = {k: v / total_mix for k, v in menu_mix.items()}

    demand_rows = [
        {"menu_item_name": item, "forecasted_orders": predicted_total_qty * weight}
        for item, weight in norm_mix.items()
    ]
    demand_df = pd.DataFrame(demand_rows)

    return calculate_ingredient_requirements(demand_df, safety_stock_pct, current_stock)


def estimate_aggregate_ingredients(
    predicted_total_qty: float,
    safety_stock_pct: float = 10.0,
) -> pd.DataFrame:
    """Convenience wrapper for Streamlit UI."""
    return estimate_ingredients_from_demand(predicted_total_qty, safety_stock_pct=safety_stock_pct)
