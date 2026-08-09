import os
import sys
import json
import sqlite3
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

# Add project root to sys.path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src.operations.staffing import categorize_demand, recommend_staff, staffing_risk_assessment
from src.operations.inventory import estimate_aggregate_ingredients, get_recipe_dataframe, RECIPE_DB

# Page Configuration
st.set_page_config(
    page_title="Restaurant Demand Intelligence & Operations Optimization System",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Professional CSS Styling
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

.stApp {
    background: #0f172a;
    font-family: 'Inter', sans-serif;
    color: #f8fafc;
}

.kpi-card {
    background: #1e293b;
    border: 1px solid #334155;
    border-radius: 10px;
    padding: 20px 16px;
    text-align: center;
    box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.1);
}
.kpi-value {
    font-size: 32px;
    font-weight: 700;
    color: #38bdf8;
}
.kpi-label {
    font-size: 11px;
    color: #94a3b8;
    text-transform: uppercase;
    letter-spacing: 1.2px;
    margin-bottom: 6px;
}

.badge-high { background: #ef4444; color: #ffffff; padding: 4px 12px; border-radius: 4px; font-weight: 600; font-size: 13px; }
.badge-med { background: #f59e0b; color: #ffffff; padding: 4px 12px; border-radius: 4px; font-weight: 600; font-size: 13px; }
.badge-low { background: #10b981; color: #ffffff; padding: 4px 12px; border-radius: 4px; font-weight: 600; font-size: 13px; }
.badge-vhigh { background: #b91c1c; color: #ffffff; padding: 4px 12px; border-radius: 4px; font-weight: 600; font-size: 13px; }

.alert-card {
    background: #1e293b;
    border-left: 4px solid;
    border-radius: 6px;
    padding: 12px 16px;
    margin: 8px 0;
    font-size: 14px;
}
.alert-red { border-color: #ef4444; }
.alert-green { border-color: #10b981; }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_artifacts():
    model_path = os.path.join(os.path.dirname(__file__), "..", "models", "demand_model.pkl")
    meta_path = os.path.join(os.path.dirname(__file__), "..", "models", "model_metadata.json")
    enc_path = os.path.join(os.path.dirname(__file__), "..", "models", "label_encoders.pkl")
    model = joblib.load(model_path) if os.path.exists(model_path) else None
    meta = json.load(open(meta_path)) if os.path.exists(meta_path) else {}
    encoders = joblib.load(enc_path) if os.path.exists(enc_path) else {}
    return model, meta, encoders


def query_db(sql):
    db_path = os.path.join(os.path.dirname(__file__), "..", "database", "restaurant_demand.db")
    if not os.path.exists(db_path):
        return pd.DataFrame()
    conn = sqlite3.connect(db_path)
    df = pd.read_sql_query(sql, conn)
    conn.close()
    return df


def auto_fetch_lags(restaurant_id: int, meal_type: str):
    """Auto-calculate exact historical calendar lags from SQLite database."""
    sql = f"""
    SELECT total_quantity FROM daily_demand
    WHERE restaurant_id = {restaurant_id} AND meal_type = '{meal_type}'
    ORDER BY date DESC LIMIT 28;
    """
    df = query_db(sql)
    if not df.empty and len(df) >= 7:
        lag_1 = float(df["total_quantity"].iloc[0])
        lag_7 = float(df["total_quantity"].iloc[min(6, len(df)-1)])
        lag_14 = float(df["total_quantity"].iloc[min(13, len(df)-1)])
        lag_28 = float(df["total_quantity"].iloc[-1])
        rolling_7 = float(df["total_quantity"].head(7).mean())
        rolling_14 = float(df["total_quantity"].head(14).mean())
        rolling_28 = float(df["total_quantity"].mean())
    else:
        lag_1, lag_7, lag_14, lag_28 = 250.0, 270.0, 260.0, 255.0
        rolling_7, rolling_14, rolling_28 = 260.0, 258.0, 256.0

    return lag_1, lag_7, lag_14, lag_28, rolling_7, rolling_14, rolling_28


model, metadata, encoders = load_artifacts()

# Navigation
st.sidebar.title("Navigation")
page = st.sidebar.radio("Select Module:", [
    "Executive Dashboard",
    "Demand Predictor & Operations",
    "What-If Scenario Analysis",
    "EDA & Visual Insights",
    "SQL Analytics Studio",
    "Model Performance & SHAP",
    "Power BI Integration Guide",
])

# Module 1: Executive Dashboard
if page == "Executive Dashboard":
    st.title("Restaurant Demand Intelligence & Operations Optimization System")
    st.caption("Author: Sanman Kadam | End-to-End Demand Forecasting, Staffing, and Inventory Optimization")

    demand_df = query_db("SELECT * FROM daily_demand")
    if not demand_df.empty:
        total_qty = demand_df["total_quantity"].sum()
        total_rev = demand_df["total_revenue"].sum()
        avg_demand = demand_df["total_quantity"].mean()
        best_model_name = metadata.get("model", "XGBoost Regressor")

        c1, c2, c3, c4 = st.columns(4)
        with c1:
            st.markdown(f'<div class="kpi-card"><div class="kpi-label">Total Aggregate Demand</div><div class="kpi-value">{total_qty:,.0f}</div></div>', unsafe_allow_html=True)
        with c2:
            st.markdown(f'<div class="kpi-card"><div class="kpi-label">Total Revenue</div><div class="kpi-value">₹{total_rev:,.0f}</div></div>', unsafe_allow_html=True)
        with c3:
            st.markdown(f'<div class="kpi-card"><div class="kpi-label">Average Demand / Slot</div><div class="kpi-value">{avg_demand:.0f}</div></div>', unsafe_allow_html=True)
        with c4:
            st.markdown(f'<div class="kpi-card"><div class="kpi-label">Selected Model</div><div class="kpi-value" style="font-size:20px;">{best_model_name}</div></div>', unsafe_allow_html=True)

        st.divider()

        st.subheader("Operational Alerts")
        high_demand = query_db("SELECT restaurant_id, total_quantity, meal_type, date FROM daily_demand ORDER BY total_quantity DESC LIMIT 5")
        low_demand = query_db("SELECT restaurant_id, total_quantity, meal_type, date FROM daily_demand ORDER BY total_quantity ASC LIMIT 3")

        ac1, ac2 = st.columns(2)
        with ac1:
            st.markdown("**High Demand Shifts (Staffing Alert)**")
            for _, row in high_demand.iterrows():
                st.markdown(f'<div class="alert-card alert-red">Restaurant #{int(row["restaurant_id"])} - {row["meal_type"]} - Demand: {int(row["total_quantity"])} units</div>', unsafe_allow_html=True)
        with ac2:
            st.markdown("**Low Demand Shifts (Cost Optimization)**")
            for _, row in low_demand.iterrows():
                st.markdown(f'<div class="alert-card alert-green">Restaurant #{int(row["restaurant_id"])} - {row["meal_type"]} - Demand: {int(row["total_quantity"])} units</div>', unsafe_allow_html=True)

        st.divider()

        daily_rev = query_db("SELECT date, SUM(total_revenue) as revenue FROM daily_demand GROUP BY date ORDER BY date")
        if not daily_rev.empty:
            fig = px.line(daily_rev, x="date", y="revenue", title="Daily Network Revenue Trend")
            fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font=dict(color="white"))
            fig.update_traces(line_color="#38bdf8")
            st.plotly_chart(fig, use_container_width=True)

# Module 2: Demand Predictor & Operations
elif page == "Demand Predictor & Operations":
    st.header("Demand Predictor & Operational Recommendations")

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Operational Context")
        restaurant_id = st.number_input("Restaurant Location ID", min_value=1, max_value=50, value=1)
        restaurant_type = st.selectbox("Restaurant Type", ["Casual Dining", "Fine Dining", "Food Stall", "Cafe", "Kopitiam"])
        meal_type = st.selectbox("Meal Type", ["Breakfast", "Lunch", "Dinner"])
        pred_date = st.date_input("Target Date")
        weather = st.selectbox("Weather Condition", ["Sunny", "Cloudy", "Rainy"])

    with c2:
        st.subheader("Market Context & Auto-Calculated Lags")
        has_promo = st.selectbox("Promotion Active?", ["No", "Yes"]) == "Yes"
        special_event = st.selectbox("Special Event?", ["No", "Yes"]) == "Yes"

        auto_lags = st.checkbox("Auto-Calculate Lags from Database History", value=True)
        if auto_lags:
            l1, l7, l14, l28, r7, r14, r28 = auto_fetch_lags(restaurant_id, meal_type)
            st.info(f"Auto-Calculated Lags: Lag_1={l1:.0f} | Lag_7={l7:.0f} | Lag_14={l14:.0f} | Rolling_7={r7:.1f}")
        else:
            l1 = st.number_input("Prior Day Demand (Lag_1)", value=250.0)
            l7 = st.number_input("Prior Week Same Day (Lag_7)", value=270.0)
            l14 = st.number_input("Bi-Weekly Demand (Lag_14)", value=260.0)
            l28 = st.number_input("Monthly Demand (Lag_28)", value=255.0)
            r7 = st.number_input("7-Day Moving Average", value=260.0)
            r14 = st.number_input("14-Day Moving Average", value=258.0)
            r28 = st.number_input("28-Day Moving Average", value=256.0)

    if st.button("Generate Forecast & Operations Plan", type="primary", use_container_width=True):
        if model is not None and encoders:
            # Encoder transformation matching model training exactly
            rt_enc = encoders["restaurant_type"].transform([restaurant_type])[0]
            mt_enc = encoders["meal_type"].transform([meal_type])[0]
            wt_enc = encoders["weather_condition"].transform([weather])[0]

            dow = pred_date.weekday()
            features = np.array([[
                rt_enc, mt_enc, wt_enc,
                int(has_promo), int(special_event), dow, pred_date.day,
                pred_date.isocalendar()[1], pred_date.month, (pred_date.month - 1) // 3 + 1,
                1 if dow >= 5 else 0, 1 if pred_date.day == 1 else 0,
                0, l1, l7, l14, l28, r7, r14, r28
            ]])

            predicted = max(10, float(model.predict(features)[0]))
            staff_rec = recommend_staff(predicted)
            inv_df = estimate_aggregate_ingredients(predicted)

            pi = metadata.get("prediction_interval_90", {})
            lower = max(0, predicted + pi.get("lower_offset", -100))
            upper = predicted + pi.get("upper_offset", 100)

            st.divider()
            st.subheader("Forecast & Resource Allocation Results")

            demand_level = staff_rec["demand_level"]
            badge_map = {"LOW": "badge-low", "MEDIUM": "badge-med", "HIGH": "badge-high", "VERY HIGH": "badge-vhigh"}

            r1, r2, r3, r4 = st.columns(4)
            with r1:
                st.markdown(f'<div class="kpi-card"><div class="kpi-label">Forecasted Demand</div><div class="kpi-value">{predicted:.0f}</div><div style="font-size:11px;color:#94a3b8">90% Range: [{lower:.0f}, {upper:.0f}]</div></div>', unsafe_allow_html=True)
            with r2:
                st.markdown(f'<div class="kpi-card"><div class="kpi-label">Demand Level</div><br><span class="{badge_map.get(demand_level, "badge-med")}">{demand_level}</span></div>', unsafe_allow_html=True)
            with r3:
                st.markdown(f'<div class="kpi-card"><div class="kpi-label">Recommended Staff</div><div class="kpi-value" style="color:#a855f7;">{staff_rec["recommended_staff"]}</div></div>', unsafe_allow_html=True)
            with r4:
                total_kg = inv_df["total_required_kg"].sum()
                st.markdown(f'<div class="kpi-card"><div class="kpi-label">Total Raw Ingredients</div><div class="kpi-value" style="color:#10b981;">{total_kg:.0f} kg</div></div>', unsafe_allow_html=True)

            st.divider()
            ic1, ic2 = st.columns(2)
            with ic1:
                st.subheader("Ingredient Procurement Requirements")
                st.dataframe(inv_df[["ingredient", "required_kg", "safety_stock_kg", "total_required_kg"]].rename(
                    columns={"ingredient": "Ingredient", "required_kg": "Required (kg)", "safety_stock_kg": "Safety Buffer (kg)", "total_required_kg": "Total Purchase (kg)"}
                ), use_container_width=True, hide_index=True)
            with ic2:
                st.subheader("Staffing Calculation Breakdown")
                st.write(f"**Base Staffing:** {staff_rec['base_staff']} personnel")
                st.write(f"**Demand Level Adjustment:** +{staff_rec['demand_bonus']} personnel")
                st.write(f"**Safety Buffer (10%):** +{staff_rec['safety_buffer']} personnel")
                st.write(f"**Total Recommended Staff:** {staff_rec['recommended_staff']} personnel")

                fig_pie = px.pie(inv_df, names="ingredient", values="total_required_kg", title="Ingredient Category Share")
                fig_pie.update_layout(paper_bgcolor="rgba(0,0,0,0)", font=dict(color="white", size=10))
                st.plotly_chart(fig_pie, use_container_width=True)

# Module 3: What-If Scenario Analysis
elif page == "What-If Scenario Analysis":
    st.header("What-If Operational Scenario Analysis")
    st.markdown("Evaluate changes in forecasted demand, staffing, and inventory requirements across operational scenarios.")

    sc1, sc2 = st.columns(2)
    with sc1:
        st.subheader("Scenario A (Baseline)")
        a_promo = st.selectbox("Promotion Status (A)", ["No", "Yes"], key="a_promo") == "Yes"
        a_weather = st.selectbox("Weather Condition (A)", ["Sunny", "Cloudy", "Rainy"], key="a_weather")
        a_weekend = st.selectbox("Weekend Status (A)", ["No", "Yes"], key="a_we") == "Yes"
        a_meal = st.selectbox("Meal Period (A)", ["Breakfast", "Lunch", "Dinner"], key="a_meal")

    with sc2:
        st.subheader("Scenario B (Alternative)")
        b_promo = st.selectbox("Promotion Status (B)", ["No", "Yes"], index=1, key="b_promo") == "Yes"
        b_weather = st.selectbox("Weather Condition (B)", ["Sunny", "Cloudy", "Rainy"], key="b_weather")
        b_weekend = st.selectbox("Weekend Status (B)", ["No", "Yes"], key="b_we") == "Yes"
        b_meal = st.selectbox("Meal Period (B)", ["Breakfast", "Lunch", "Dinner"], key="b_meal")

    if st.button("Evaluate Scenarios", type="primary", use_container_width=True):
        if model is not None and encoders:
            mt_enc_a = encoders["meal_type"].transform([a_meal])[0]
            wt_enc_a = encoders["weather_condition"].transform([a_weather])[0]
            mt_enc_b = encoders["meal_type"].transform([b_meal])[0]
            wt_enc_b = encoders["weather_condition"].transform([b_weather])[0]

            def make_features(promo, wt_enc, weekend, mt_enc, lag=250):
                return np.array([[0, mt_enc, wt_enc, int(promo), 0,
                                  5 if weekend else 2, 15, 30, 6, 2, int(weekend), 0, 0,
                                  lag, lag, lag, lag, lag, lag, lag]])

            pred_a = max(10, float(model.predict(make_features(a_promo, wt_enc_a, a_weekend, mt_enc_a))[0]))
            pred_b = max(10, float(model.predict(make_features(b_promo, wt_enc_b, b_weekend, mt_enc_b))[0]))
            diff = pred_b - pred_a
            pct = (diff / pred_a * 100) if pred_a > 0 else 0

            st.divider()
            rc1, rc2, rc3 = st.columns(3)
            with rc1:
                st.markdown(f'<div class="kpi-card"><div class="kpi-label">Scenario A Forecast</div><div class="kpi-value">{pred_a:.0f}</div></div>', unsafe_allow_html=True)
            with rc2:
                st.markdown(f'<div class="kpi-card"><div class="kpi-label">Scenario B Forecast</div><div class="kpi-value">{pred_b:.0f}</div></div>', unsafe_allow_html=True)
            with rc3:
                st.markdown(f'<div class="kpi-card"><div class="kpi-label">Variance</div><div class="kpi-value">{diff:+.0f} ({pct:+.1f}%)</div></div>', unsafe_allow_html=True)

            staff_a = recommend_staff(pred_a)
            staff_b = recommend_staff(pred_b)
            comp_df = pd.DataFrame({
                "Metric": ["Forecasted Demand", "Demand Level", "Recommended Staff", "Required Ingredients (kg)"],
                "Scenario A": [f"{pred_a:.0f}", staff_a["demand_level"], staff_a["recommended_staff"], f"{pred_a * 0.25:.0f}"],
                "Scenario B": [f"{pred_b:.0f}", staff_b["demand_level"], staff_b["recommended_staff"], f"{pred_b * 0.25:.0f}"],
            })
            st.table(comp_df)

# Module 4: EDA & Visual Insights
elif page == "EDA & Visual Insights":
    st.header("Exploratory Data Analysis & Business Insights")
    demand_df = query_db("SELECT * FROM daily_demand")

    if not demand_df.empty:
        tab1, tab2, tab3 = st.tabs(["Meal & Temporal Patterns", "Weather & Promotion Impact", "Restaurant Performance"])

        with tab1:
            fig = px.histogram(demand_df, x="meal_type", y="total_quantity", color="meal_type", title="Demand Volume by Meal Type", barmode="group")
            fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font=dict(color="white"))
            st.plotly_chart(fig, use_container_width=True)

            fig2 = px.box(demand_df, x="is_weekend", y="total_quantity", title="Weekend vs Weekday Demand Distribution")
            fig2.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font=dict(color="white"))
            st.plotly_chart(fig2, use_container_width=True)

        with tab2:
            fig3 = px.box(demand_df, x="weather_condition", y="total_quantity", color="has_promotion", title="Demand Variance by Weather Condition and Promotion Status")
            fig3.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font=dict(color="white"))
            st.plotly_chart(fig3, use_container_width=True)

        with tab3:
            rest_df = demand_df.groupby("restaurant_id")["total_revenue"].sum().reset_index().sort_values("total_revenue", ascending=False).head(15)
            fig4 = px.bar(rest_df, x="restaurant_id", y="total_revenue", title="Top 15 Restaurants by Total Sales Revenue", color="total_revenue")
            fig4.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font=dict(color="white"))
            st.plotly_chart(fig4, use_container_width=True)

# Module 5: SQL Analytics Studio
elif page == "SQL Analytics Studio":
    st.header("SQL Analytics Studio")

    preset = st.selectbox("Select Analytical Query:", [
        "Restaurant Performance Ranking",
        "Meal Type Demand Analysis",
        "Weather Impact on Demand",
        "Promotion Uplift Analysis",
        "Weekend vs Weekday Effect",
        "Under/Over-Performing Restaurants",
        "Top Menu Items",
        "Custom Query",
    ])

    queries = {
        "Restaurant Performance Ranking": "SELECT restaurant_id, restaurant_type, SUM(total_quantity) AS total_demand, ROUND(SUM(total_revenue),2) AS revenue FROM daily_demand GROUP BY restaurant_id ORDER BY revenue DESC LIMIT 15;",
        "Meal Type Demand Analysis": "SELECT meal_type, COUNT(*) AS slots, SUM(total_quantity) AS total_demand, ROUND(AVG(total_quantity),2) AS avg_demand FROM daily_demand GROUP BY meal_type ORDER BY total_demand DESC;",
        "Weather Impact on Demand": "SELECT weather_condition, COUNT(*) AS slots, ROUND(AVG(total_quantity),2) AS avg_demand, SUM(total_quantity) AS total_demand FROM daily_demand GROUP BY weather_condition ORDER BY avg_demand DESC;",
        "Promotion Uplift Analysis": "SELECT CASE WHEN has_promotion=1 THEN 'Promotion Active' ELSE 'No Promotion' END AS status, COUNT(*) AS slots, ROUND(AVG(total_quantity),2) AS avg_demand, ROUND(SUM(total_revenue),2) AS revenue FROM daily_demand GROUP BY has_promotion;",
        "Weekend vs Weekday Effect": "SELECT CASE WHEN is_weekend=1 THEN 'Weekend' ELSE 'Weekday' END AS type, ROUND(AVG(total_quantity),2) AS avg_demand, ROUND(SUM(total_revenue),2) AS revenue FROM daily_demand GROUP BY is_weekend;",
        "Under/Over-Performing Restaurants": "SELECT * FROM vw_restaurant_performance LIMIT 20;",
        "Top Menu Items": "SELECT menu_item_name, SUM(quantity_sold) AS total_sold, ROUND(SUM(total_revenue),2) AS revenue FROM orders GROUP BY menu_item_name ORDER BY total_sold DESC LIMIT 10;",
    }

    sql = queries[preset] if preset != "Custom Query" else st.text_area("Write SQL Query:", value="SELECT * FROM daily_demand LIMIT 10;")

    st.code(sql, language="sql")
    if st.button("Execute Query", type="primary"):
        result = query_db(sql)
        if not result.empty:
            st.success(f"Executed successfully. Returned {len(result)} records.")
            st.dataframe(result, use_container_width=True, hide_index=True)
        else:
            st.warning("No records returned.")

# Module 6: Model Performance & SHAP
elif page == "Model Performance & SHAP":
    st.header("Machine Learning Evaluation & SHAP Interpretability")

    if metadata:
        metrics = metadata.get("metrics", {})
        if metrics:
            metrics_df = pd.DataFrame(metrics).T.reset_index().rename(columns={"index": "Model"})
            st.subheader("Model Evaluation Benchmarks")
            st.dataframe(metrics_df, use_container_width=True, hide_index=True)

        wf = metadata.get("walk_forward_metrics", {})
        if wf:
            st.subheader("Walk-Forward Validation Summary")
            st.write(f"**Aggregate MAE:** {wf.get('MAE')} | **R²:** {wf.get('R2')} | **WAPE:** {wf.get('WAPE%')}% | **Bias:** {wf.get('Bias%')}%")

        pi = metadata.get("prediction_interval_90", {})
        if pi:
            st.write(f"**90% Calibration Prediction Interval:** [{pi.get('lower_offset')}, +{pi.get('upper_offset')}]")

    st.divider()
    plot_dir = os.path.join(os.path.dirname(__file__), "..", "notebooks", "plots")
    fc1, fc2 = st.columns(2)
    with fc1:
        st.subheader("Feature Importance")
        fi_path = os.path.join(plot_dir, "feature_importance.png")
        if os.path.exists(fi_path):
            st.image(fi_path, use_container_width=True)
    with fc2:
        st.subheader("SHAP Feature Summary")
        shap_path = os.path.join(plot_dir, "shap_summary.png")
        if os.path.exists(shap_path):
            st.image(shap_path, use_container_width=True)

    avp_path = os.path.join(plot_dir, "actual_vs_predicted.png")
    if os.path.exists(avp_path):
        st.subheader("Actual vs Predicted Demand (with 90% Prediction Interval)")
        st.image(avp_path, use_container_width=True)

# Module 7: Power BI Integration Guide
elif page == "Power BI Integration Guide":
    st.header("Power BI Integration Guide")
    guide_path = os.path.join(os.path.dirname(__file__), "..", "dashboard", "power_bi_guide.md")
    if os.path.exists(guide_path):
        with open(guide_path) as f:
            st.markdown(f.read())
