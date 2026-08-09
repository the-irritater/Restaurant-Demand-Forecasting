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

# Add project root
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src.operations.staffing import categorize_demand, recommend_staff, staffing_risk_assessment
from src.operations.inventory import estimate_aggregate_ingredients, get_recipe_dataframe, RECIPE_DB

# ── Page Config ────────────────────────────────────────────────
st.set_page_config(
    page_title="Restaurant Demand Intelligence System",
    page_icon="🍽️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom Dark Theme CSS ──────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

.stApp {
    background: linear-gradient(135deg, #0f172a 0%, #1e293b 50%, #0f172a 100%);
    font-family: 'Inter', sans-serif;
    color: #e2e8f0;
}

.kpi-card {
    background: rgba(30, 41, 59, 0.85);
    border: 1px solid rgba(99, 102, 241, 0.25);
    border-radius: 16px;
    padding: 24px 20px;
    text-align: center;
    backdrop-filter: blur(12px);
    transition: transform 0.2s, box-shadow 0.2s;
}
.kpi-card:hover { transform: translateY(-2px); box-shadow: 0 8px 25px rgba(99,102,241,0.2); }
.kpi-value { font-size: 36px; font-weight: 700; background: linear-gradient(135deg, #818cf8, #6366f1); -webkit-background-clip: text; -webkit-text-fill-color: transparent; }
.kpi-label { font-size: 12px; color: #94a3b8; text-transform: uppercase; letter-spacing: 1.5px; margin-bottom: 8px; }

.badge-high { background: #ef4444; color: #fff; padding: 5px 14px; border-radius: 20px; font-weight: 600; font-size: 14px; }
.badge-med { background: #f59e0b; color: #fff; padding: 5px 14px; border-radius: 20px; font-weight: 600; font-size: 14px; }
.badge-low { background: #10b981; color: #fff; padding: 5px 14px; border-radius: 20px; font-weight: 600; font-size: 14px; }
.badge-vhigh { background: #dc2626; color: #fff; padding: 5px 14px; border-radius: 20px; font-weight: 600; font-size: 14px; }

.alert-card { background: rgba(30, 41, 59, 0.7); border-left: 4px solid; border-radius: 8px; padding: 12px 16px; margin: 8px 0; }
.alert-red { border-color: #ef4444; }
.alert-yellow { border-color: #f59e0b; }
.alert-green { border-color: #10b981; }
</style>
""", unsafe_allow_html=True)


# ── Cached Loaders ─────────────────────────────────────────────
@st.cache_resource
def load_model():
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


model, metadata, encoders = load_model()

# ── Sidebar ────────────────────────────────────────────────────
st.sidebar.markdown("## 🍽️ Navigation")
page = st.sidebar.radio("Select Module:", [
    "🏠 Executive Dashboard",
    "🔮 Demand Predictor & Operations",
    "🔄 What-If Scenario Analysis",
    "📊 EDA & Visual Insights",
    "💾 SQL Analytics Studio",
    "🧠 Model Performance & SHAP",
    "📈 Power BI Guide",
])

# ════════════════════════════════════════════════════════════════
# PAGE 1: EXECUTIVE DASHBOARD
# ════════════════════════════════════════════════════════════════
if page == "🏠 Executive Dashboard":
    st.title("🍽️ Restaurant Demand Intelligence & Operations Optimization System")
    st.caption("Author: Sanman Kadam | End-to-End Demand Forecasting → Staffing → Inventory → Decision Support")

    # Top KPIs
    demand_df = query_db("SELECT * FROM daily_demand")
    if not demand_df.empty:
        total_qty = demand_df["total_quantity"].sum()
        total_rev = demand_df["total_revenue"].sum()
        avg_demand = demand_df["total_quantity"].mean()
        n_restaurants = demand_df["restaurant_id"].nunique()

        c1, c2, c3, c4 = st.columns(4)
        with c1:
            st.markdown(f'<div class="kpi-card"><div class="kpi-label">Total Demand</div><div class="kpi-value">{total_qty:,.0f}</div></div>', unsafe_allow_html=True)
        with c2:
            st.markdown(f'<div class="kpi-card"><div class="kpi-label">Total Revenue</div><div class="kpi-value">₹{total_rev:,.0f}</div></div>', unsafe_allow_html=True)
        with c3:
            st.markdown(f'<div class="kpi-card"><div class="kpi-label">Avg Demand/Slot</div><div class="kpi-value">{avg_demand:.0f}</div></div>', unsafe_allow_html=True)
        with c4:
            xgb_r2 = metadata.get("metrics", {}).get("XGBoost", {}).get("R2", "N/A")
            st.markdown(f'<div class="kpi-card"><div class="kpi-label">Model R²</div><div class="kpi-value">{xgb_r2}</div></div>', unsafe_allow_html=True)

        st.markdown("---")

        # Operations Alerts
        st.subheader("⚡ Operations Alerts")
        high_demand = query_db("SELECT restaurant_id, total_quantity, meal_type, date FROM daily_demand ORDER BY total_quantity DESC LIMIT 5")
        low_demand = query_db("SELECT restaurant_id, total_quantity, meal_type, date FROM daily_demand ORDER BY total_quantity ASC LIMIT 3")

        ac1, ac2 = st.columns(2)
        with ac1:
            st.markdown("**🔴 High-Demand Slots (Staffing Alert)**")
            for _, row in high_demand.iterrows():
                st.markdown(f'<div class="alert-card alert-red">Restaurant #{int(row["restaurant_id"])} — {row["meal_type"]} — Demand: {int(row["total_quantity"])} items</div>', unsafe_allow_html=True)
        with ac2:
            st.markdown("**🟢 Low-Demand Slots (Cost Optimization)**")
            for _, row in low_demand.iterrows():
                st.markdown(f'<div class="alert-card alert-green">Restaurant #{int(row["restaurant_id"])} — {row["meal_type"]} — Demand: {int(row["total_quantity"])} items</div>', unsafe_allow_html=True)

        st.markdown("---")

        # Revenue Trend
        daily_rev = query_db("SELECT date, SUM(total_revenue) as revenue FROM daily_demand GROUP BY date ORDER BY date")
        if not daily_rev.empty:
            fig = px.line(daily_rev, x="date", y="revenue", title="Daily Revenue Trend")
            fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font=dict(color="white"))
            fig.update_traces(line_color="#6366f1")
            st.plotly_chart(fig, use_container_width=True)


# ════════════════════════════════════════════════════════════════
# PAGE 2: DEMAND PREDICTOR & OPERATIONS
# ════════════════════════════════════════════════════════════════
elif page == "🔮 Demand Predictor & Operations":
    st.header("🔮 AI Demand Predictor & Operational Recommendations")

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("📋 Input Parameters")
        restaurant_type = st.selectbox("Restaurant Type", ["Casual Dining", "Fine Dining", "Food Stall", "Cafe", "Kopitiam"])
        meal_type = st.selectbox("Meal Type", ["Breakfast", "Lunch", "Dinner"])
        pred_date = st.date_input("Forecast Date")
        weather = st.selectbox("Weather Forecast", ["Sunny", "Cloudy", "Rainy"])

    with c2:
        st.subheader("⚡ Context")
        has_promo = st.selectbox("Promotion Active?", ["No", "Yes"]) == "Yes"
        special_event = st.selectbox("Special Event?", ["No", "Yes"]) == "Yes"
        lag_1 = st.number_input("Yesterday's Demand (Lag_1)", value=250.0)
        lag_7 = st.number_input("Last Week Same Day (Lag_7)", value=270.0)
        rolling_7 = st.number_input("7-Day Rolling Average", value=260.0)

    if st.button("🔮 Generate Forecast & Operations Plan", type="primary", use_container_width=True):
        if model is not None:
            # Encode categoricals
            rt_map = {"Casual Dining": 0, "Cafe": 1, "Fine Dining": 2, "Food Stall": 3, "Kopitiam": 4}
            mt_map = {"Breakfast": 0, "Dinner": 1, "Lunch": 2}
            wt_map = {"Cloudy": 0, "Rainy": 1, "Sunny": 2}

            dow = pred_date.weekday()
            features = np.array([[
                rt_map.get(restaurant_type, 0), mt_map.get(meal_type, 0), wt_map.get(weather, 2),
                int(has_promo), int(special_event), dow, pred_date.day,
                pred_date.isocalendar()[1], pred_date.month, (pred_date.month - 1) // 3 + 1,
                1 if dow >= 5 else 0, 1 if pred_date.day == 1 else 0,
                0, lag_1, lag_7, lag_1, lag_1, rolling_7, rolling_7, rolling_7
            ]])

            predicted = max(10, float(model.predict(features)[0]))
            staff_rec = recommend_staff(predicted)
            inv_df = estimate_aggregate_ingredients(predicted)

            # Prediction Interval
            pi = metadata.get("prediction_interval_90", {})
            lower = predicted + pi.get("lower_offset", -100)
            upper = predicted + pi.get("upper_offset", 100)

            st.markdown("---")
            st.subheader("📈 Forecast Results")

            demand_level = staff_rec["demand_level"]
            badge_map = {"LOW": "badge-low", "MEDIUM": "badge-med", "HIGH": "badge-high", "VERY HIGH": "badge-vhigh"}

            r1, r2, r3, r4 = st.columns(4)
            with r1:
                st.markdown(f'<div class="kpi-card"><div class="kpi-label">Predicted Demand</div><div class="kpi-value">{predicted:.0f}</div><div style="font-size:11px;color:#94a3b8">Range: {lower:.0f} — {upper:.0f}</div></div>', unsafe_allow_html=True)
            with r2:
                st.markdown(f'<div class="kpi-card"><div class="kpi-label">Demand Level</div><br><span class="{badge_map.get(demand_level, "badge-med")}">{demand_level}</span></div>', unsafe_allow_html=True)
            with r3:
                st.markdown(f'<div class="kpi-card"><div class="kpi-label">Recommended Staff</div><div class="kpi-value" style="background:linear-gradient(135deg,#a855f7,#7c3aed);-webkit-background-clip:text;-webkit-text-fill-color:transparent;">{staff_rec["recommended_staff"]}</div></div>', unsafe_allow_html=True)
            with r4:
                total_kg = inv_df["total_required_kg"].sum()
                st.markdown(f'<div class="kpi-card"><div class="kpi-label">Total Ingredients</div><div class="kpi-value" style="background:linear-gradient(135deg,#10b981,#059669);-webkit-background-clip:text;-webkit-text-fill-color:transparent;">{total_kg:.0f} kg</div></div>', unsafe_allow_html=True)

            st.markdown("---")
            ic1, ic2 = st.columns(2)
            with ic1:
                st.subheader("📦 Ingredient Procurement List")
                st.dataframe(inv_df[["ingredient", "required_kg", "safety_stock_kg", "total_required_kg"]].rename(
                    columns={"ingredient": "Ingredient", "required_kg": "Required (kg)", "safety_stock_kg": "Safety Stock (kg)", "total_required_kg": "Total (kg)"}
                ), use_container_width=True, hide_index=True)
            with ic2:
                st.subheader("👥 Staffing Breakdown")
                st.write(f"**Base Staff:** {staff_rec['base_staff']}")
                st.write(f"**Demand Bonus:** +{staff_rec['demand_bonus']}")
                st.write(f"**Safety Buffer (10%):** +{staff_rec['safety_buffer']}")
                st.write(f"**→ RECOMMENDED: {staff_rec['recommended_staff']} staff**")

                fig_pie = px.pie(inv_df, names="ingredient", values="total_required_kg", title="Ingredient Distribution")
                fig_pie.update_layout(paper_bgcolor="rgba(0,0,0,0)", font=dict(color="white", size=10))
                st.plotly_chart(fig_pie, use_container_width=True)


# ════════════════════════════════════════════════════════════════
# PAGE 3: WHAT-IF SCENARIO ANALYSIS
# ════════════════════════════════════════════════════════════════
elif page == "🔄 What-If Scenario Analysis":
    st.header("🔄 What-If Scenario Comparison")
    st.markdown("Compare demand forecasts under different operational scenarios.")

    sc1, sc2 = st.columns(2)
    with sc1:
        st.subheader("Scenario A")
        a_promo = st.selectbox("Promotion (A)", ["No", "Yes"], key="a_promo") == "Yes"
        a_weather = st.selectbox("Weather (A)", ["Sunny", "Cloudy", "Rainy"], key="a_weather")
        a_weekend = st.selectbox("Weekend (A)", ["No", "Yes"], key="a_we") == "Yes"
        a_meal = st.selectbox("Meal Type (A)", ["Breakfast", "Lunch", "Dinner"], key="a_meal")

    with sc2:
        st.subheader("Scenario B")
        b_promo = st.selectbox("Promotion (B)", ["No", "Yes"], index=1, key="b_promo") == "Yes"
        b_weather = st.selectbox("Weather (B)", ["Sunny", "Cloudy", "Rainy"], key="b_weather")
        b_weekend = st.selectbox("Weekend (B)", ["No", "Yes"], key="b_we") == "Yes"
        b_meal = st.selectbox("Meal Type (B)", ["Breakfast", "Lunch", "Dinner"], key="b_meal")

    if st.button("⚡ Compare Scenarios", type="primary", use_container_width=True):
        if model is not None:
            mt_map = {"Breakfast": 0, "Dinner": 1, "Lunch": 2}
            wt_map = {"Cloudy": 0, "Rainy": 1, "Sunny": 2}

            def make_features(promo, weather, weekend, meal, lag=250):
                return np.array([[0, mt_map[meal], wt_map[weather], int(promo), 0,
                                  5 if weekend else 2, 15, 30, 6, 2, int(weekend), 0, 0,
                                  lag, lag, lag, lag, lag, lag, lag]])

            pred_a = max(10, float(model.predict(make_features(a_promo, a_weather, a_weekend, a_meal))[0]))
            pred_b = max(10, float(model.predict(make_features(b_promo, b_weather, b_weekend, b_meal))[0]))
            diff = pred_b - pred_a
            pct = (diff / pred_a * 100) if pred_a > 0 else 0

            st.markdown("---")
            rc1, rc2, rc3 = st.columns(3)
            with rc1:
                st.markdown(f'<div class="kpi-card"><div class="kpi-label">Scenario A</div><div class="kpi-value">{pred_a:.0f}</div></div>', unsafe_allow_html=True)
            with rc2:
                st.markdown(f'<div class="kpi-card"><div class="kpi-label">Scenario B</div><div class="kpi-value">{pred_b:.0f}</div></div>', unsafe_allow_html=True)
            with rc3:
                color = "#10b981" if diff > 0 else "#ef4444"
                st.markdown(f'<div class="kpi-card"><div class="kpi-label">Impact</div><div class="kpi-value" style="background:{color};-webkit-background-clip:text;-webkit-text-fill-color:transparent;">{diff:+.0f} ({pct:+.1f}%)</div></div>', unsafe_allow_html=True)

            staff_a = recommend_staff(pred_a)
            staff_b = recommend_staff(pred_b)
            comp_df = pd.DataFrame({
                "Metric": ["Predicted Demand", "Demand Level", "Recommended Staff", "Est. Ingredients (kg)"],
                "Scenario A": [f"{pred_a:.0f}", staff_a["demand_level"], staff_a["recommended_staff"], f"{pred_a * 0.25:.0f}"],
                "Scenario B": [f"{pred_b:.0f}", staff_b["demand_level"], staff_b["recommended_staff"], f"{pred_b * 0.25:.0f}"],
            })
            st.table(comp_df)


# ════════════════════════════════════════════════════════════════
# PAGE 4: EDA & VISUAL INSIGHTS
# ════════════════════════════════════════════════════════════════
elif page == "📊 EDA & Visual Insights":
    st.header("📊 Exploratory Data Analysis & Business Trends")
    demand_df = query_db("SELECT * FROM daily_demand")

    if not demand_df.empty:
        tab1, tab2, tab3 = st.tabs(["Meal & Time", "Weather & Promotion", "Restaurant Performance"])

        with tab1:
            fig = px.histogram(demand_df, x="meal_type", y="total_quantity", color="meal_type", title="Total Demand by Meal Type", barmode="group")
            fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font=dict(color="white"))
            st.plotly_chart(fig, use_container_width=True)

            fig2 = px.box(demand_df, x="is_weekend", y="total_quantity", title="Weekend vs Weekday Demand Distribution")
            fig2.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font=dict(color="white"))
            st.plotly_chart(fig2, use_container_width=True)

        with tab2:
            fig3 = px.box(demand_df, x="weather_condition", y="total_quantity", color="has_promotion", title="Weather × Promotion Impact on Demand")
            fig3.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font=dict(color="white"))
            st.plotly_chart(fig3, use_container_width=True)

        with tab3:
            rest_df = demand_df.groupby("restaurant_id")["total_revenue"].sum().reset_index().sort_values("total_revenue", ascending=False).head(15)
            fig4 = px.bar(rest_df, x="restaurant_id", y="total_revenue", title="Top 15 Restaurants by Revenue", color="total_revenue")
            fig4.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font=dict(color="white"))
            st.plotly_chart(fig4, use_container_width=True)


# ════════════════════════════════════════════════════════════════
# PAGE 5: SQL ANALYTICS STUDIO
# ════════════════════════════════════════════════════════════════
elif page == "💾 SQL Analytics Studio":
    st.header("💾 SQL Database Query & Analytics Studio")

    preset = st.selectbox("Choose Query:", [
        "Restaurant Performance Ranking",
        "Meal Type Demand Analysis",
        "Weather Impact on Demand",
        "Promotion Uplift Analysis",
        "Weekend vs Weekday Effect",
        "Under/Over-Performing Restaurants",
        "Top Menu Items",
        "Custom SQL Query",
    ])

    queries = {
        "Restaurant Performance Ranking": "SELECT restaurant_id, restaurant_type, SUM(total_quantity) AS total_demand, ROUND(SUM(total_revenue),2) AS revenue FROM daily_demand GROUP BY restaurant_id ORDER BY revenue DESC LIMIT 15;",
        "Meal Type Demand Analysis": "SELECT meal_type, COUNT(*) AS slots, SUM(total_quantity) AS total_demand, ROUND(AVG(total_quantity),2) AS avg_demand FROM daily_demand GROUP BY meal_type ORDER BY total_demand DESC;",
        "Weather Impact on Demand": "SELECT weather_condition, COUNT(*) AS slots, ROUND(AVG(total_quantity),2) AS avg_demand, SUM(total_quantity) AS total_demand FROM daily_demand GROUP BY weather_condition ORDER BY avg_demand DESC;",
        "Promotion Uplift Analysis": "SELECT CASE WHEN has_promotion=1 THEN 'Promo Active' ELSE 'No Promo' END AS status, COUNT(*) AS slots, ROUND(AVG(total_quantity),2) AS avg_demand, ROUND(SUM(total_revenue),2) AS revenue FROM daily_demand GROUP BY has_promotion;",
        "Weekend vs Weekday Effect": "SELECT CASE WHEN is_weekend=1 THEN 'Weekend' ELSE 'Weekday' END AS type, ROUND(AVG(total_quantity),2) AS avg_demand, ROUND(SUM(total_revenue),2) AS revenue FROM daily_demand GROUP BY is_weekend;",
        "Under/Over-Performing Restaurants": "SELECT * FROM vw_restaurant_performance LIMIT 20;",
        "Top Menu Items": "SELECT menu_item_name, SUM(quantity_sold) AS total_sold, ROUND(SUM(total_revenue),2) AS revenue FROM orders GROUP BY menu_item_name ORDER BY total_sold DESC LIMIT 10;",
    }

    if preset != "Custom SQL Query":
        sql = queries[preset]
    else:
        sql = st.text_area("Write SQL:", value="SELECT * FROM daily_demand LIMIT 10;")

    st.code(sql, language="sql")
    if st.button("▶ Execute Query", type="primary"):
        result = query_db(sql)
        if not result.empty:
            st.success(f"Returned {len(result)} rows")
            st.dataframe(result, use_container_width=True, hide_index=True)
        else:
            st.warning("No results returned.")


# ════════════════════════════════════════════════════════════════
# PAGE 6: MODEL PERFORMANCE & SHAP
# ════════════════════════════════════════════════════════════════
elif page == "🧠 Model Performance & SHAP":
    st.header("🧠 ML Model Benchmarks & SHAP Interpretability")

    if metadata:
        metrics = metadata.get("metrics", {})
        if metrics:
            metrics_df = pd.DataFrame(metrics).T.reset_index().rename(columns={"index": "Model"})
            st.subheader("📊 Model Comparison Table")
            st.dataframe(metrics_df, use_container_width=True, hide_index=True)

        wf = metadata.get("walk_forward_metrics", {})
        if wf:
            st.subheader("🔄 Walk-Forward Validation Results")
            st.write(f"**Aggregate MAE:** {wf.get('MAE')} | **R²:** {wf.get('R2')} | **MAPE:** {wf.get('MAPE')}%")

        pi = metadata.get("prediction_interval_90", {})
        if pi:
            st.write(f"**90% Prediction Interval:** [{pi.get('lower_offset')}, +{pi.get('upper_offset')}]")

    st.markdown("---")
    plot_dir = os.path.join(os.path.dirname(__file__), "..", "notebooks", "plots")
    fc1, fc2 = st.columns(2)
    with fc1:
        st.subheader("Feature Importance")
        fi_path = os.path.join(plot_dir, "feature_importance.png")
        if os.path.exists(fi_path):
            st.image(fi_path, use_container_width=True)
    with fc2:
        st.subheader("SHAP Summary")
        shap_path = os.path.join(plot_dir, "shap_summary.png")
        if os.path.exists(shap_path):
            st.image(shap_path, use_container_width=True)

    avp_path = os.path.join(plot_dir, "actual_vs_predicted.png")
    if os.path.exists(avp_path):
        st.subheader("Actual vs Predicted (with 90% Interval)")
        st.image(avp_path, use_container_width=True)


# ════════════════════════════════════════════════════════════════
# PAGE 7: POWER BI GUIDE
# ════════════════════════════════════════════════════════════════
elif page == "📈 Power BI Guide":
    st.header("📈 Power BI Dashboard Integration Guide")
    guide_path = os.path.join(os.path.dirname(__file__), "..", "dashboard", "power_bi_guide.md")
    if os.path.exists(guide_path):
        with open(guide_path) as f:
            st.markdown(f.read())
