"""
Weight Loss / Gain Predictor — Indian Food Edition
────────────────────────────────────────────────────
Daily food diary powered by 1014 Indian dishes (Indian_Food_Nutrition_Processed.csv),
BMR/TDEE personal calorie calculator, exercise tracker, macro analysis,
and weight prediction using the 7700 kcal/kg model.
"""

import os
import streamlit as st
import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Weight Predictor · Indian Food Edition",
    page_icon="⚖️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Dataset paths ─────────────────────────────────────────────────────────────
_HERE = os.path.dirname(os.path.abspath(__file__))
_CSV_CANDIDATES = [
    os.path.join(_HERE, "Indian_Food_Nutrition_Processed.csv"),
    os.path.join(r"C:\Users\SHREYANSH\Downloads\archive (2)",
                 "Indian_Food_Nutrition_Processed.csv"),
    "Indian_Food_Nutrition_Processed.csv",
]


@st.cache_data(show_spinner="Loading Indian food database …")
def load_food_data() -> pd.DataFrame:
    for path in _CSV_CANDIDATES:
        if os.path.exists(path):
            df = pd.read_csv(path)
            df.columns = df.columns.str.strip()
            # Rename for convenience
            df = df.rename(columns={
                "Dish Name":          "dish",
                "Calories (kcal)":    "calories",
                "Carbohydrates (g)":  "carbs",
                "Protein (g)":        "protein",
                "Fats (g)":           "fat",
                "Free Sugar (g)":     "sugar",
                "Fibre (g)":          "fibre",
                "Sodium (mg)":        "sodium",
                "Calcium (mg)":       "calcium",
                "Iron (mg)":          "iron",
                "Vitamin C (mg)":     "vitamin_c",
            })
            # Handle the folate column (may have encoding issue in name)
            folate_col = [c for c in df.columns if "olate" in c or "olat" in c]
            if folate_col:
                df = df.rename(columns={folate_col[0]: "folate"})
            df = df.sort_values("dish").reset_index(drop=True)
            return df
    st.error("Dataset not found. Place `Indian_Food_Nutrition_Processed.csv` in the app folder.",
             icon="🚫")
    st.stop()


food_df = load_food_data()
DISH_NAMES = food_df["dish"].tolist()
MEAL_TYPES = ["🌅 Breakfast", "🍵 Morning Snack", "🍱 Lunch", "🍪 Evening Snack", "🌙 Dinner"]

# ── Activity multipliers ──────────────────────────────────────────────────────
ACTIVITY_LABELS = {
    "Sedentary (little/no exercise)":              1.2,
    "Lightly active (1–3 days/week)":              1.375,
    "Moderately active (3–5 days/week)":           1.55,
    "Very active (6–7 days/week)":                 1.725,
    "Extra active (physical job / 2× training)":   1.9,
}

# ── Exercise calories burned per 30 min (~70 kg person) ──────────────────────
EXERCISE_KCAL = {
    "No exercise":               0,
    "Walking (moderate)":      140,
    "Running (5 km/h)":        240,
    "Running (10 km/h)":       350,
    "Cycling (moderate)":      210,
    "Swimming":                250,
    "Weight training":         160,
    "Yoga / Stretching":        90,
    "HIIT / Circuit training": 310,
    "Dancing":                 170,
}

# ── Helpers ───────────────────────────────────────────────────────────────────
def mifflin_bmr(weight_kg, height_cm, age, sex):
    base = 10 * weight_kg + 6.25 * height_cm - 5 * age
    return base + 5 if sex == "Male" else base - 161

def calc_tdee(bmr, activity_key):
    return bmr * ACTIVITY_LABELS[activity_key]

def predict_weight(start_kg, tdee, daily_intake, days):
    """7700 kcal ≈ 1 kg fat. Returns weight array day 0…days."""
    return start_kg + ((daily_intake - tdee) / 7700) * np.arange(0, days + 1)

def get_nutrition(dish_name, qty_g):
    """Return scaled nutrition for a dish at given grams (data is per 100g)."""
    row = food_df[food_df["dish"] == dish_name].iloc[0]
    scale = qty_g / 100
    return {
        "calories": row["calories"] * scale,
        "protein":  row["protein"]  * scale,
        "carbs":    row["carbs"]    * scale,
        "fat":      row["fat"]      * scale,
        "fibre":    row["fibre"]    * scale,
        "sugar":    row["sugar"]    * scale,
        "sodium":   row["sodium"]   * scale,
        "calcium":  row["calcium"]  * scale,
        "iron":     row["iron"]     * scale,
    }


# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### 👤 Personal Profile")
    sex      = st.segmented_control("Sex", ["Male", "Female"], default="Male", key="sex")
    age      = st.slider("Age (years)", 15, 80, 25, key="age")
    height   = st.slider("Height (cm)", 140, 220, 170, key="height")
    weight   = st.slider("Current weight (kg)", 40, 150, 70, key="weight")
    activity = st.selectbox("Activity level", list(ACTIVITY_LABELS.keys()), index=2, key="activity")
    goal     = st.segmented_control(
        "Goal",
        ["📉 Lose weight", "⚖️ Maintain", "📈 Gain weight"],
        default="📉 Lose weight", key="goal",
    )
    pred_days = st.slider("Prediction horizon (days)", 7, 365, 90, key="pred_days")

    st.divider()
    st.markdown("### 🏃 Exercise Today")
    exercise_type = st.selectbox("Exercise type", list(EXERCISE_KCAL.keys()), key="ex_type")
    ex_duration   = st.slider("Duration (min)", 0, 180, 30, key="ex_duration")

    st.divider()
    st.markdown("### 🔍 Food Explorer Filters")
    cal_range = st.slider("Calorie range (kcal/100g)", 0, 850,
                          (0, 850), key="cal_range")
    min_protein = st.slider("Min protein (g/100g)", 0.0, 40.0, 0.0,
                            step=0.5, key="min_protein")

# ── Derived values ────────────────────────────────────────────────────────────
bmr_val        = mifflin_bmr(weight, height, age, sex)
tdee_val       = calc_tdee(bmr_val, activity)
ex_burn        = EXERCISE_KCAL[exercise_type] * (ex_duration / 30)
effective_tdee = tdee_val + ex_burn

goal_surplus = {"📉 Lose weight": -500, "⚖️ Maintain": 0, "📈 Gain weight": +300}
goal_calories = effective_tdee + goal_surplus[goal]

bmi = weight / ((height / 100) ** 2)
bmi_cat = ("Underweight" if bmi < 18.5 else "Normal" if bmi < 25
           else "Overweight" if bmi < 30 else "Obese")

# ── Page header ───────────────────────────────────────────────────────────────
st.markdown("# ⚖️ Weight Loss / Gain Predictor — Indian Food Edition")
st.caption(
    f"Powered by **{len(food_df)} Indian dishes** · "
    "Daily food diary · Calorie tracker · Weight prediction · Nutrition analysis"
)
st.divider()

# ── KPI bar ───────────────────────────────────────────────────────────────────
k1, k2, k3, k4, k5, k6 = st.columns(6)
k1.metric("BMR",           f"{bmr_val:,.0f} kcal",     help="Calories burned at complete rest")
k2.metric("TDEE",          f"{tdee_val:,.0f} kcal",    help="Total daily burn from activity level")
k3.metric("Exercise burn", f"{ex_burn:,.0f} kcal",     help="Extra calories burned from today's exercise")
k4.metric("Effective TDEE",f"{effective_tdee:,.0f} kcal")
k5.metric("BMI",           f"{bmi:.1f} — {bmi_cat}")
k6.metric("Daily goal",    f"{goal_calories:,.0f} kcal", help="Target calories to reach your goal")
st.divider()

# ── Tabs ──────────────────────────────────────────────────────────────────────
tab_diary, tab_pred, tab_explore, tab_top, tab_about = st.tabs([
    "🍽️ Daily Food Diary",
    "📈 Weight Prediction",
    "🔍 Food Explorer",
    "🏆 Top Foods",
    "ℹ️ About",
])

# ═══════════════════════════════════════════════════════════════════════════════
# TAB 1 — DAILY FOOD DIARY
# ═══════════════════════════════════════════════════════════════════════════════
with tab_diary:
    st.subheader("🍽️ What did you eat today?", divider="gray")
    st.markdown(
        "Pick Indian dishes from the **1014-item database**, select your meal, "
        "and enter quantity in grams. All nutrition is calculated instantly."
    )

    # ── Add / Remove rows ─────────────────────────────────────────────────────
    if "diary_rows" not in st.session_state:
        st.session_state.diary_rows = [
            {"meal": MEAL_TYPES[0], "dish": DISH_NAMES[0], "qty": 150}
        ]

    b1, b2, _ = st.columns([1, 1, 6])
    if b1.button("➕ Add food item", key="add_row"):
        st.session_state.diary_rows.append(
            {"meal": MEAL_TYPES[0], "dish": DISH_NAMES[0], "qty": 150}
        )
    if b2.button("🗑️ Remove last", key="remove_row"):
        if len(st.session_state.diary_rows) > 1:
            st.session_state.diary_rows.pop()

    st.markdown("---")

    # Column headers
    h1, h2, h3, h4 = st.columns([2, 4, 1, 1])
    h1.markdown("**Meal**")
    h2.markdown("**Dish (search & select)**")
    h3.markdown("**Qty (g)**")
    h4.markdown("**Calories**")

    # ── Render diary rows ─────────────────────────────────────────────────────
    diary_records = []
    for i, row in enumerate(st.session_state.diary_rows):
        c1, c2, c3, c4 = st.columns([2, 4, 1, 1])
        meal = c1.selectbox("Meal", MEAL_TYPES,
                            index=MEAL_TYPES.index(row["meal"]),
                            key=f"meal_{i}", label_visibility="collapsed")
        dish = c2.selectbox("Dish", DISH_NAMES,
                            index=DISH_NAMES.index(row["dish"]),
                            key=f"dish_{i}", label_visibility="collapsed")
        qty  = c3.number_input("g", min_value=10, max_value=2000,
                               value=row["qty"], step=10,
                               key=f"qty_{i}", label_visibility="collapsed")
        nutr = get_nutrition(dish, qty)
        c4.markdown(
            f"<div style='padding-top:.4rem;font-size:.85rem;"
            f"font-weight:700;color:#2563eb'>{nutr['calories']:.0f} kcal</div>",
            unsafe_allow_html=True,
        )
        st.session_state.diary_rows[i] = {"meal": meal, "dish": dish, "qty": qty}
        diary_records.append({
            "Meal":        meal,
            "Dish":        dish,
            "Qty (g)":     qty,
            "Calories":    round(nutr["calories"], 1),
            "Protein (g)": round(nutr["protein"], 1),
            "Carbs (g)":   round(nutr["carbs"], 1),
            "Fat (g)":     round(nutr["fat"], 1),
            "Fibre (g)":   round(nutr["fibre"], 1),
            "Sodium (mg)": round(nutr["sodium"], 1),
        })

    # ── Summary ───────────────────────────────────────────────────────────────
    diary_df    = pd.DataFrame(diary_records)
    total_kcal  = diary_df["Calories"].sum()
    total_prot  = diary_df["Protein (g)"].sum()
    total_carb  = diary_df["Carbs (g)"].sum()
    total_fat   = diary_df["Fat (g)"].sum()
    total_fibre = diary_df["Fibre (g)"].sum()
    total_sodium= diary_df["Sodium (mg)"].sum()
    net_surplus = total_kcal - effective_tdee

    st.markdown("---")
    st.markdown("### 📊 Today's Nutrition Summary")

    s1, s2, s3, s4, s5, s6 = st.columns(6)
    s1.metric("Calories eaten",    f"{total_kcal:.0f} kcal")
    s2.metric("Daily goal",        f"{goal_calories:.0f} kcal")
    sign = "+" if net_surplus >= 0 else ""
    delta_col = "normal" if net_surplus <= 0 else "inverse"
    s3.metric("Net surplus/deficit", f"{sign}{net_surplus:.0f} kcal",
              delta=f"{sign}{net_surplus:.0f}", delta_color=delta_col)
    s4.metric("Protein",  f"{total_prot:.1f} g")
    s5.metric("Carbs",    f"{total_carb:.1f} g")
    s6.metric("Fat",      f"{total_fat:.1f} g")

    s7, s8, _ = st.columns([1, 1, 4])
    s7.metric("Fibre",   f"{total_fibre:.1f} g",  help="Target: 25–30g/day")
    s8.metric("Sodium",  f"{total_sodium:.0f} mg", help="Target: <2300mg/day")

    # Calorie progress bar
    pct = min(total_kcal / max(goal_calories, 1), 1.5)
    bar_col = "#22c55e" if total_kcal <= goal_calories else "#ef4444"
    st.markdown(
        f"<div style='margin:.5rem 0 .2rem;font-size:.8rem;color:#57606a'>"
        f"Calories consumed vs goal — {total_kcal:.0f} / {goal_calories:.0f} kcal</div>"
        f"<div style='background:#e5e7eb;border-radius:6px;height:16px;overflow:hidden'>"
        f"<div style='width:{min(pct*100,100):.1f}%;background:{bar_col};"
        f"height:100%;border-radius:6px'></div></div>",
        unsafe_allow_html=True,
    )

    # Recommendation
    st.markdown("")
    if net_surplus < -750:
        st.warning("⚠️ Very large deficit (>750 kcal below TDEE). Risk of muscle loss — eat a bit more.", icon="⚠️")
    elif net_surplus < -100:
        st.success(f"✅ Healthy deficit of {abs(net_surplus):.0f} kcal. Great for steady fat loss!", icon="✅")
    elif abs(net_surplus) <= 100:
        st.info("🎯 Maintenance calories — weight stays stable.", icon="ℹ️")
    else:
        st.warning(f"⚠️ Surplus of {net_surplus:.0f} kcal. Add exercise or reduce portion size.", icon="⚠️")

    st.markdown("---")
    st.markdown("### 🧾 Full Food Log")
    st.dataframe(
        diary_df, hide_index=True, use_container_width=True,
        column_config={
            "Calories":    st.column_config.ProgressColumn("Calories", min_value=0, max_value=800, format="%.0f kcal"),
            "Protein (g)": st.column_config.NumberColumn(format="%.1f g"),
            "Carbs (g)":   st.column_config.NumberColumn(format="%.1f g"),
            "Fat (g)":     st.column_config.NumberColumn(format="%.1f g"),
            "Fibre (g)":   st.column_config.NumberColumn(format="%.1f g"),
            "Sodium (mg)": st.column_config.NumberColumn(format="%.0f mg"),
        },
    )

    # Per-meal chart
    st.markdown("### 📋 Calories by Meal")
    meal_summary = (
        diary_df.groupby("Meal")[["Calories", "Protein (g)", "Carbs (g)", "Fat (g)"]]
        .sum().round(1)
        .reindex([m for m in MEAL_TYPES if m in diary_df["Meal"].unique()])
    )
    st.bar_chart(meal_summary[["Calories"]], color=["#3b82f6"], height=250)

    mc1, mc2 = st.columns(2)
    with mc1:
        st.markdown("**Meal-wise breakdown**")
        st.dataframe(meal_summary, use_container_width=True)
    with mc2:
        st.markdown("**Macronutrient split**")
        macro_df = pd.DataFrame({
            "Macro":    ["Protein",          "Carbohydrates",    "Fat"],
            "Grams":    [round(total_prot,1), round(total_carb,1), round(total_fat,1)],
            "Calories": [round(total_prot*4,1), round(total_carb*4,1), round(total_fat*9,1)],
            "% of total": [
                round(total_prot*4/max(total_kcal,1)*100, 1),
                round(total_carb*4/max(total_kcal,1)*100, 1),
                round(total_fat*9/max(total_kcal,1)*100, 1),
            ],
        })
        st.dataframe(macro_df, hide_index=True, use_container_width=True)

    # Weight prediction from diary
    st.markdown("---")
    st.markdown("### 📈 Weight prediction from today's food log")
    st.caption(f"If you eat exactly today's {total_kcal:.0f} kcal every day for {pred_days} days …")

    days_arr = np.arange(0, pred_days + 1)
    w_diary  = predict_weight(weight, effective_tdee, total_kcal, pred_days)
    w_goal   = predict_weight(weight, effective_tdee, goal_calories, pred_days)

    chart_df = pd.DataFrame({
        "Day":               days_arr,
        "Today's intake":    w_diary,
        "Goal calories":     w_goal,
    }).set_index("Day")
    st.line_chart(chart_df, color=["#3b82f6", "#22c55e"], height=300)
    st.caption("Blue = today's food log intake | Green = goal calories")

    pw1, pw2 = st.columns(2)
    pw1.metric(f"Projected weight in {pred_days} days (today's intake)",
               f"{w_diary[-1]:.1f} kg", delta=f"{w_diary[-1]-weight:+.1f} kg")
    pw2.metric(f"Projected weight in {pred_days} days (goal calories)",
               f"{w_goal[-1]:.1f} kg", delta=f"{w_goal[-1]-weight:+.1f} kg")


# ═══════════════════════════════════════════════════════════════════════════════
# TAB 2 — WEIGHT PREDICTION (manual)
# ═══════════════════════════════════════════════════════════════════════════════
with tab_pred:
    st.subheader("📈 Personal Weight Forecast", divider="gray")
    col_inp, col_chart = st.columns([1, 2])

    with col_inp:
        daily_cal = st.number_input(
            "Daily calorie intake (kcal)",
            min_value=500, max_value=6000,
            value=int(goal_calories), step=50, key="daily_cal",
            help="Adjust manually, or use the diary tab for food-based prediction.",
        )
        net_s = daily_cal - effective_tdee
        col_s = "#ef4444" if net_s > 100 else "#22c55e" if net_s < -100 else "#f59e0b"
        sign_s = "+" if net_s >= 0 else ""
        st.markdown(
            f"Net surplus/deficit: "
            f"<span style='color:{col_s};font-weight:700'>{sign_s}{net_s:.0f} kcal/day</span>",
            unsafe_allow_html=True,
        )

        proj = predict_weight(weight, effective_tdee, daily_cal, pred_days)[-1]
        dk   = proj - weight
        st.metric(f"Weight after {pred_days} days",
                  f"{proj:.1f} kg",
                  delta=f"{'+' if dk>=0 else ''}{dk:.1f} kg")

        st.markdown("---")
        milestones = []
        for d in range(0, pred_days + 1, max(pred_days // 6, 7)):
            w = predict_weight(weight, effective_tdee, daily_cal, d)[-1]
            milestones.append({"Day": d, "Weight (kg)": round(w, 2), "Change (kg)": round(w-weight, 2)})
        st.dataframe(pd.DataFrame(milestones), hide_index=True,
                     column_config={
                         "Weight (kg)": st.column_config.NumberColumn(format="%.2f kg"),
                         "Change (kg)": st.column_config.NumberColumn(format="%.2f kg"),
                     })

    with col_chart:
        days_arr = np.arange(0, pred_days + 1)
        cdf = pd.DataFrame({
            "Day": days_arr,
            "Your plan":     predict_weight(weight, effective_tdee, daily_cal, pred_days),
            "−300 kcal/day": predict_weight(weight, effective_tdee, daily_cal-300, pred_days),
            "+300 kcal/day": predict_weight(weight, effective_tdee, daily_cal+300, pred_days),
        }).set_index("Day")
        st.line_chart(cdf, color=["#3b82f6","#22c55e","#ef4444"], height=380)
        st.caption("Blue = your plan | Green = −300 kcal/day | Red = +300 kcal/day")

    st.markdown("#### 💡 Recommendation")
    if net_s < -750:
        st.warning("Deficit too aggressive (>750 kcal). Stay at 300–500 kcal deficit for safety.", icon="⚠️")
    elif net_s < -100:
        st.success(f"Healthy deficit — {abs(dk):.1f} kg loss projected in {pred_days} days.", icon="✅")
    elif net_s < 100:
        st.info("Maintenance — weight stays stable.", icon="ℹ️")
    else:
        st.info(f"Calorie surplus — expect +{dk:.1f} kg in {pred_days} days.", icon="📈")


# ═══════════════════════════════════════════════════════════════════════════════
# TAB 3 — FOOD EXPLORER  (from Indian dataset)
# ═══════════════════════════════════════════════════════════════════════════════
with tab_explore:
    st.subheader("🔍 Explore 1014 Indian Dishes", divider="gray")
    st.caption("Search, filter, and compare nutrition across the full Indian food database.")

    # Search
    search = st.text_input("🔎 Search dish name", placeholder="Type to filter… e.g. biryani, dal, roti")

    # Apply sidebar filters + search
    mask = (
        food_df["calories"].between(cal_range[0], cal_range[1]) &
        (food_df["protein"] >= min_protein)
    )
    if search.strip():
        mask &= food_df["dish"].str.contains(search.strip(), case=False, na=False)

    filtered = food_df[mask].copy()
    st.markdown(f"**{len(filtered)} dishes** match your filters")

    # Sort control
    sort_col = st.selectbox("Sort by", ["calories", "protein", "carbs", "fat", "fibre", "sodium"],
                            key="sort_col")
    sort_asc = st.checkbox("Ascending order", value=False, key="sort_asc")
    filtered = filtered.sort_values(sort_col, ascending=sort_asc).reset_index(drop=True)

    # Show table
    display_cols = ["dish", "calories", "protein", "carbs", "fat", "fibre", "sugar", "sodium", "calcium", "iron"]
    st.dataframe(
        filtered[display_cols].rename(columns={
            "dish":     "Dish Name",
            "calories": "Calories (kcal)",
            "protein":  "Protein (g)",
            "carbs":    "Carbs (g)",
            "fat":      "Fat (g)",
            "fibre":    "Fibre (g)",
            "sugar":    "Sugar (g)",
            "sodium":   "Sodium (mg)",
            "calcium":  "Calcium (mg)",
            "iron":     "Iron (mg)",
        }),
        hide_index=True,
        use_container_width=True,
        height=380,
        column_config={
            "Calories (kcal)": st.column_config.ProgressColumn(
                min_value=0, max_value=850, format="%.0f"),
            "Protein (g)": st.column_config.NumberColumn(format="%.1f g"),
            "Carbs (g)":   st.column_config.NumberColumn(format="%.1f g"),
            "Fat (g)":     st.column_config.NumberColumn(format="%.1f g"),
        },
    )

    st.markdown("---")
    st.markdown("#### 📊 Calorie Distribution of All Dishes")
    # Bin calories into buckets
    bins = [0, 50, 100, 150, 200, 300, 400, 500, 600, 850]
    labels = ["0–50","50–100","100–150","150–200","200–300","300–400","400–500","500–600","600+"]
    food_df["cal_bin"] = pd.cut(food_df["calories"], bins=bins, labels=labels, right=True)
    bin_counts = food_df["cal_bin"].value_counts().reindex(labels).fillna(0).reset_index()
    bin_counts.columns = ["Calorie range", "Number of dishes"]
    st.bar_chart(bin_counts.set_index("Calorie range"), color=["#3b82f6"], height=280)
    st.caption("Number of dishes in each calorie bucket (per 100g serving)")

    st.markdown("---")
    st.markdown("#### 🧪 Compare two dishes")
    cmp1_dish = st.selectbox("Dish 1", DISH_NAMES, index=0, key="cmp1")
    cmp2_dish = st.selectbox("Dish 2", DISH_NAMES, index=10, key="cmp2")
    cmp_qty   = st.slider("Comparison quantity (g)", 50, 500, 150, key="cmp_qty")

    n1 = get_nutrition(cmp1_dish, cmp_qty)
    n2 = get_nutrition(cmp2_dish, cmp_qty)

    cmp_df = pd.DataFrame({
        "Nutrient": ["Calories (kcal)", "Protein (g)", "Carbs (g)", "Fat (g)", "Fibre (g)", "Sodium (mg)"],
        cmp1_dish:  [round(n1["calories"],1), round(n1["protein"],1), round(n1["carbs"],1),
                     round(n1["fat"],1),       round(n1["fibre"],1),   round(n1["sodium"],0)],
        cmp2_dish:  [round(n2["calories"],1), round(n2["protein"],1), round(n2["carbs"],1),
                     round(n2["fat"],1),       round(n2["fibre"],1),   round(n2["sodium"],0)],
    })
    cc1, cc2 = st.columns(2)
    with cc1:
        st.dataframe(cmp_df, hide_index=True, use_container_width=True)
    with cc2:
        pivot = cmp_df.set_index("Nutrient")[[cmp1_dish, cmp2_dish]].head(4)
        st.bar_chart(pivot.T, height=240)
        st.caption("Top 4 nutrients compared (calories, protein, carbs, fat)")


# ═══════════════════════════════════════════════════════════════════════════════
# TAB 4 — TOP FOODS  (rankings from dataset)
# ═══════════════════════════════════════════════════════════════════════════════
with tab_top:
    st.subheader("🏆 Top & Bottom Foods by Nutrition", divider="gray")

    n_show = st.slider("Show top/bottom N dishes", 5, 30, 10, key="n_show")

    t1, t2 = st.columns(2)
    with t1:
        st.markdown(f"**🔴 Top {n_show} highest-calorie dishes**")
        st.dataframe(
            food_df.nlargest(n_show, "calories")[["dish","calories","protein","fat"]]
            .rename(columns={"dish":"Dish","calories":"Calories","protein":"Protein","fat":"Fat"})
            .reset_index(drop=True),
            hide_index=True, use_container_width=True,
            column_config={"Calories": st.column_config.ProgressColumn(min_value=0, max_value=850, format="%.0f kcal")},
        )
        st.markdown(f"**🟢 Top {n_show} lowest-calorie dishes**")
        st.dataframe(
            food_df.nsmallest(n_show, "calories")[["dish","calories","protein","fat"]]
            .rename(columns={"dish":"Dish","calories":"Calories","protein":"Protein","fat":"Fat"})
            .reset_index(drop=True),
            hide_index=True, use_container_width=True,
            column_config={"Calories": st.column_config.ProgressColumn(min_value=0, max_value=850, format="%.0f kcal")},
        )
    with t2:
        st.markdown(f"**💪 Top {n_show} highest-protein dishes**")
        st.dataframe(
            food_df.nlargest(n_show, "protein")[["dish","protein","calories","fat"]]
            .rename(columns={"dish":"Dish","protein":"Protein","calories":"Calories","fat":"Fat"})
            .reset_index(drop=True),
            hide_index=True, use_container_width=True,
            column_config={"Protein": st.column_config.ProgressColumn(min_value=0, max_value=50, format="%.1f g")},
        )
        st.markdown(f"**🌾 Top {n_show} highest-fibre dishes**")
        st.dataframe(
            food_df.nlargest(n_show, "fibre")[["dish","fibre","calories","protein"]]
            .rename(columns={"dish":"Dish","fibre":"Fibre","calories":"Calories","protein":"Protein"})
            .reset_index(drop=True),
            hide_index=True, use_container_width=True,
            column_config={"Fibre": st.column_config.ProgressColumn(min_value=0, max_value=20, format="%.1f g")},
        )

    st.markdown("---")
    st.markdown("#### 📉 Protein vs Calories — All 1014 dishes")
    scatter_df = food_df[["dish","calories","protein","fat"]].dropna()
    # bin by fat for colour hinting via size
    st.markdown("*Each point is a dish. High-protein, low-calorie dishes appear top-left.*")
    st.scatter_chart(
        scatter_df.rename(columns={"calories":"Calories","protein":"Protein (g)"}),
        x="Calories", y="Protein (g)", size="fat",
        color="#3b82f6", height=380,
    )

    st.markdown("---")
    st.markdown("#### 📊 Average macros across all 1014 dishes")
    avg_macros = pd.DataFrame({
        "Nutrient":       ["Calories (kcal)", "Protein (g)", "Carbs (g)", "Fat (g)", "Fibre (g)"],
        "Average / 100g": [food_df[c].mean().round(2) for c in
                           ["calories","protein","carbs","fat","fibre"]],
        "Min":            [food_df[c].min().round(2) for c in
                           ["calories","protein","carbs","fat","fibre"]],
        "Max":            [food_df[c].max().round(2) for c in
                           ["calories","protein","carbs","fat","fibre"]],
    })
    st.dataframe(avg_macros, hide_index=True, use_container_width=True)


# ═══════════════════════════════════════════════════════════════════════════════
# TAB 5 — ABOUT
# ═══════════════════════════════════════════════════════════════════════════════
with tab_about:
    st.subheader("ℹ️ About this application", divider="gray")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown(f"""
**What this app does**

1. **Daily Food Diary** — Pick from **{len(food_df)} real Indian dishes** with full
   nutrition data (calories, protein, carbs, fat, fibre, sodium, calcium, iron,
   vitamins). Select meal, quantity in grams — calories and macros update instantly.

2. **Weight Prediction** — Uses the Mifflin–St Jeor BMR equation and the
   7700 kcal/kg fat model to project your weight over any horizon (7–365 days).

3. **Food Explorer** — Search, filter and compare any dish from the database.
   Calorie distribution histogram, side-by-side dish comparison tool.

4. **Top Foods** — Rankings by calories, protein, fibre. Protein vs calorie
   scatter plot across all 1014 dishes.
""")
    with c2:
        st.markdown(f"""
**Data sources**

| Source | Coverage |
|---|---|
| Indian Food Nutrition Dataset | **{len(food_df)} Indian dishes** · 11 nutrients per dish |
| Mifflin–St Jeor equation (1990) | Individual BMR calculation |
| 7700 kcal ≈ 1 kg fat rule | Weight change projection |
| MET-based estimates | Exercise calorie burn |

**Technologies**

`Python 3` · `Streamlit` · `Pandas` · `NumPy` · `scikit-learn`

**Nutrient columns in dataset**

Calories · Carbohydrates · Protein · Fats · Free Sugar · Fibre ·
Sodium · Calcium · Iron · Vitamin C · Folate
""")
    st.info(
        "**Disclaimer:** For educational and informational purposes only. "
        "Not medical advice. Consult a registered dietitian before making "
        "significant dietary changes.",
        icon="ℹ️",
    )

# ── Footer ────────────────────────────────────────────────────────────────────
st.markdown(
    "<div style='text-align:center;margin-top:2rem;color:#9ca3af;font-size:.8rem'>"
    f"Weight Predictor · {len(food_df)} Indian Dishes · Built with Streamlit"
    "</div>",
    unsafe_allow_html=True,
)
