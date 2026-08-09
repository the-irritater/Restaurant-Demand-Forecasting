"""
Data Validation Module — Data Quality Checks & Reporting
Restaurant Demand Intelligence & Operations Optimization System
Author: Sanman Kadam
"""

import pandas as pd
import json
import os


def validate_raw_data(df: pd.DataFrame) -> dict:
    """Run comprehensive data quality checks and return a structured report."""
    report = {
        "rows_processed": len(df),
        "columns_count": len(df.columns),
        "column_names": df.columns.tolist(),
        "duplicate_rows": int(df.duplicated().sum()),
        "total_missing_values": int(df.isnull().sum().sum()),
        "missing_by_column": {col: int(v) for col, v in df.isnull().sum().items()},
        "negative_quantities": int((df["quantity_sold"] < 0).sum()) if "quantity_sold" in df.columns else 0,
        "zero_quantities": int((df["quantity_sold"] == 0).sum()) if "quantity_sold" in df.columns else 0,
        "negative_prices": int((df["actual_selling_price"] < 0).sum()) if "actual_selling_price" in df.columns else 0,
        "invalid_dates": 0,
        "unique_restaurants": int(df["restaurant_id"].nunique()) if "restaurant_id" in df.columns else 0,
        "unique_menu_items": int(df["menu_item_name"].nunique()) if "menu_item_name" in df.columns else 0,
        "unique_meal_types": df["meal_type"].unique().tolist() if "meal_type" in df.columns else [],
        "unique_weather": df["weather_condition"].unique().tolist() if "weather_condition" in df.columns else [],
        "quality_gates": {},
        "overall_status": "PASS"
    }

    # Quality gates
    gates = {}
    gates["no_duplicates"] = "PASS" if report["duplicate_rows"] == 0 else "WARNING"
    gates["no_missing_critical"] = "PASS" if report["total_missing_values"] == 0 else "WARNING"
    gates["no_negative_qty"] = "PASS" if report["negative_quantities"] == 0 else "FAIL"
    gates["no_negative_price"] = "PASS" if report["negative_prices"] == 0 else "FAIL"
    gates["sufficient_rows"] = "PASS" if len(df) >= 1000 else "WARNING"
    report["quality_gates"] = gates

    if "FAIL" in gates.values():
        report["overall_status"] = "FAIL"
    elif "WARNING" in gates.values():
        report["overall_status"] = "WARNING"

    return report


def save_quality_report(report: dict, path: str = "reports/data_quality_report.json"):
    """Save the quality report to disk."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(report, f, indent=4, default=str)
    return path


def print_quality_report(report: dict):
    """Pretty-print the data quality report."""
    print("=" * 60)
    print("           DATA QUALITY REPORT")
    print("=" * 60)
    print(f"  Rows processed:        {report['rows_processed']:,}")
    print(f"  Columns:               {report['columns_count']}")
    print(f"  Duplicate rows:        {report['duplicate_rows']}")
    print(f"  Total missing values:  {report['total_missing_values']}")
    print(f"  Negative quantities:   {report['negative_quantities']}")
    print(f"  Zero quantities:       {report['zero_quantities']}")
    print(f"  Negative prices:       {report['negative_prices']}")
    print(f"  Unique restaurants:    {report['unique_restaurants']}")
    print(f"  Unique menu items:     {report['unique_menu_items']}")
    print("-" * 60)
    print("  Quality Gates:")
    for gate, status in report["quality_gates"].items():
        icon = "✅" if status == "PASS" else ("⚠️" if status == "WARNING" else "❌")
        print(f"    {icon} {gate}: {status}")
    print("-" * 60)
    overall_icon = "✅" if report["overall_status"] == "PASS" else ("⚠️" if report["overall_status"] == "WARNING" else "❌")
    print(f"  Overall Status: {overall_icon} {report['overall_status']}")
    print("=" * 60)
