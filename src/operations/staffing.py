"""
Staffing Optimization Module — Demand Categories & Staff Recommendations
Restaurant Demand Intelligence & Operations Optimization System
Author: Sanman Kadam
"""

import numpy as np
import pandas as pd


# ── Demand Categorization ──────────────────────────────────────

def categorize_demand(predicted_qty, thresholds=None):
    """Categorize demand level from predicted quantity.
    
    Default thresholds based on dataset distribution:
        LOW:       < 200
        MEDIUM:    200 - 400
        HIGH:      400 - 700
        VERY HIGH: >= 700
    """
    if thresholds is None:
        thresholds = {"LOW": 200, "MEDIUM": 400, "HIGH": 700}

    if predicted_qty < thresholds["LOW"]:
        return "LOW"
    elif predicted_qty < thresholds["MEDIUM"]:
        return "MEDIUM"
    elif predicted_qty < thresholds["HIGH"]:
        return "HIGH"
    else:
        return "VERY HIGH"


# ── Staffing Recommendation Engine ─────────────────────────────

def recommend_staff(
    predicted_qty,
    staff_capacity=50,
    safety_factor_pct=10,
    demand_level=None,
):
    """
    Calculate recommended staff count with safety buffer and demand adjustments.

    Formula:
        base_staff = ceil(predicted_qty / staff_capacity)
        adjustment = demand-level bonus (0 / +1 / +2 / +3)
        safety     = ceil(base_staff * safety_factor_pct / 100)
        recommended = base_staff + adjustment + safety

    Parameters
    ----------
    predicted_qty : float — forecasted demand quantity
    staff_capacity : int — items one staff member can handle per shift
    safety_factor_pct : float — percentage safety buffer (default 10%)
    demand_level : str or None — if None, auto-computed from predicted_qty

    Returns
    -------
    dict with staffing breakdown
    """
    if demand_level is None:
        demand_level = categorize_demand(predicted_qty)

    base_staff = int(np.ceil(predicted_qty / staff_capacity))

    # Demand-level bonus staff
    bonus_map = {"LOW": 0, "MEDIUM": 1, "HIGH": 2, "VERY HIGH": 3}
    bonus = bonus_map.get(demand_level, 0)

    # Safety buffer
    safety_buffer = int(np.ceil(base_staff * safety_factor_pct / 100))

    recommended = base_staff + bonus + safety_buffer
    recommended = max(recommended, 1)  # at least 1

    return {
        "predicted_quantity": round(predicted_qty, 1),
        "demand_level": demand_level,
        "base_staff": base_staff,
        "demand_bonus": bonus,
        "safety_buffer": safety_buffer,
        "recommended_staff": recommended,
        "staff_capacity": staff_capacity,
        "safety_factor_pct": safety_factor_pct,
    }


def staffing_risk_assessment(recommended, available):
    """Assess staffing risk given recommended vs available staff."""
    gap = recommended - available
    if gap > 2:
        return {"status": "CRITICAL", "gap": gap, "message": f"Staff shortage of {gap}. Immediate hiring/overtime needed."}
    elif gap > 0:
        return {"status": "WARNING", "gap": gap, "message": f"Understaffed by {gap}. Consider shift adjustments."}
    elif gap == 0:
        return {"status": "OPTIMAL", "gap": 0, "message": "Staffing meets demand perfectly."}
    else:
        return {"status": "OVERSTAFFED", "gap": gap, "message": f"Overstaffed by {abs(gap)}. Consider reducing shifts."}
