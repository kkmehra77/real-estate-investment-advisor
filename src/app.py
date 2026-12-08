import os
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns

st.set_page_config(page_title="Real Estate Investment Advisor", page_icon="🏠", layout="wide")

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


# ================= Data aur Models load karna =================
@st.cache_data
def load_data():
    return pd.read_csv(os.path.join(BASE_DIR, "data", "app_data.csv"))

@st.cache_resource
def load_models():
    cls = joblib.load(os.path.join(BASE_DIR, "models", "best_classifier.joblib"))
    reg = joblib.load(os.path.join(BASE_DIR, "models", "best_regressor.joblib"))
    return cls, reg

@st.cache_data
def load_results():
    folder = os.path.join(BASE_DIR, "outputs", "model_results")
    return (pd.read_csv(os.path.join(folder, "classification_results.csv")),
            pd.read_csv(os.path.join(folder, "regression_results.csv")))


# ================= Helper functions =================
def make_input(col, container):
    """Column ke type ke hisaab se khud widget bana deta hai."""
    series = df[col]
    label = col.replace("_", " ")
    if not pd.api.types.is_numeric_dtype(series):
        options = sorted(series.dropna().unique().tolist())
        return container.selectbox(label, options, key=col)
    lo, hi, mid = float(series.min()), float(series.max()), float(series.median())
    if pd.api.types.is_integer_dtype(series):
        return container.number_input(label, min_value=int(lo), max_value=int(hi),
                                      value=int(mid), step=1, key=col)
    return container.number_input(label, min_value=lo, max_value=hi, value=mid, key=col)

def get_importance(pipe, top=15):
    """Model ke liye sabse important features nikalta hai."""
    prep = pipe.named_steps["prep"]
    model = pipe.named_steps["model"]
    names = prep.get_feature_names_out()
    if hasattr(model, "feature_importances_"):
        vals = model.feature_importances_
    elif hasattr(model, "coef_"):
        vals = np.abs(model.coef_).ravel()
    else:
        return None
    s = pd.Series(vals, index=[n.replace("num__", "").replace("cat__", "") for n in names])
    return s.sort_values(ascending=False).head(top).sort_values()


df = load_data()
cls_bundle, reg_bundle = load_models()
cls_model, reg_model = cls_bundle["model"], reg_bundle["model"]
features = cls_bundle["features"]

st.title("🏠 Real Estate Investment Advisor")
st.caption("Property achha investment hai ya nahi, aur 5 saal baad uski price kitni hogi.")

tab1, tab2, tab3, tab4 = st.tabs(
    ["🔮 Prediction", "🔎 Property Search", "📊 Market Insights", "🧠 Model Info"])


# ================= TAB 1: Prediction =================
with tab1:
    st.subheader("Property ki details bharo")

    c1, c2 = st.columns(2)
    state = c1.selectbox("State", sorted(df["State"].dropna().unique()), key="State")
    cities = sorted(df.loc[df["State"] == state, "City"].dropna().unique())
    city = c2.selectbox("City", cities, key="City")
    inputs = {"State": state, "City": city}

    other = [f for f in features if f not in ("State", "City", "Age_of_Property")]
    cols = st.columns(3)
    for i, f in enumerate(other):
        inputs[f] = make_input(f, cols[i % 3])

    # Age khud nikal lete hain
    if "Age_of_Property" in features:
        inputs["Age_of_Property"] = 2026 - inputs["Year_Built"]

    if st.button("🔮 Predict karo", type="primary"):
        X_new = pd.DataFrame([inputs])[features]

        pred = int(cls_model.predict(X_new)[0])
        p_good = float(cls_model.predict_proba(X_new)[0][1])
        future = float(reg_model.predict(X_new)[0])
        current = float(inputs["Price_in_Lakhs"])

        r1, r2 = st.columns(2)
        with r1:
            st.markdown("### Kya ye Good Investment hai?")
            if pred == 1:
                st.success("✅ Haan, Good Investment hai!")
            else:
                st.warning("❌ Ye Good Investment nahi lag raha.")
            confidence = p_good if pred == 1 else 1 - p_good
            st.metric("Model Confidence", f"{confidence * 100:.1f}%")
            st.progress(p_good, text=f"Good Investment ki probability: {p_good * 100:.1f}%")

        with r2:
            st.markdown("### 5 saal baad estimated price")
            growth = (future / current) ** (1 / 5) - 1
            st.metric("Estimated Price after 5 Years",
                      f"₹ {future:,.2f} Lakhs",
                      delta=f"{(future / current - 1) * 100:.1f}% vs abhi")
            st.caption(f"≈ ₹ {future / 100:,.2f} Crore  |  Implied saalana growth: {growth * 100:.1f}%")


# ================= TAB 2: Property Search =================
with tab2:
    st.subheader("Properties filter karo")

    f1, f2, f3 = st.columns(3)
    states = f1.multiselect("State", sorted(df["State"].unique()))
    cities_all = sorted(df[df["State"].isin(states)]["City"].unique()) if states else sorted(df["City"].unique())
    sel_cities = f2.multiselect("City", cities_all)
    bhks = f3.multiselect("BHK", sorted(df["BHK"].unique()))

    f4, f5, f6 = st.columns(3)
    pmin, pmax = float(df["Price_in_Lakhs"].min()), float(df["Price_in_Lakhs"].max())
    price_range = f4.slider("Price (Lakhs)", pmin, pmax, (pmin, pmax))
    smin, smax = float(df["Size_in_SqFt"].min()), float(df["Size_in_SqFt"].max())
    size_range = f5.slider("Size (SqFt)", smin, smax, (smin, smax))
    only_good = f6.checkbox("Sirf Good Investments dikhao")

    result = df[df["Price_in_Lakhs"].between(*price_range) & df["Size_in_SqFt"].between(*size_range)]
    if states:
        result = result[result["State"].isin(states)]
    if sel_cities:
        result = result[result["City"].isin(sel_cities)]
    if bhks:
        result = result[result["BHK"].isin(bhks)]
    if only_good:
        result = result[result["Good_Investment"] == 1]

    st.write(f"**{len(result):,}** properties mili (pehli 200 dikha rahe hain)")
    show_cols = ["State", "City", "Locality", "Property_Type", "BHK", "Size_in_SqFt",
                 "Price_in_Lakhs", "Good_Investment", "Future_Price_5Y"]
    st.dataframe(result[show_cols].head(200), use_container_width=True)


# ================= TAB 3: Market Insights =================
with tab3:
    st.subheader("Location-wise Heatmap")
    pivot = df.pivot_table(index="City", columns="BHK", values="Price_per_SqFt", aggfunc="mean")
    fig, ax = plt.subplots(figsize=(10, 7))
    sns.heatmap(pivot, annot=True, fmt=".0f", cmap="YlOrRd", ax=ax)
    ax.set_title("Average Price per SqFt (City vs BHK)")
    st.pyplot(fig)

    st.subheader("Price Trend (Year Built ke hisaab se)")
    pick = st.selectbox("City chuno", sorted(df["City"].unique()), key="trend_city")
    trend = df[df["City"] == pick].groupby("Year_Built")["Price_in_Lakhs"].mean()
    st.line_chart(trend)

    st.subheader("City-wise Average Price (Lakhs)")
    st.bar_chart(df.groupby("City")["Price_in_Lakhs"].mean().sort_values())


# ================= TAB 4: Model Info =================
with tab4:
    cls_res, reg_res = load_results()

    st.subheader("Classification Models (Good Investment)")
    st.write(f"Best model: **{cls_bundle['name']}**")
    st.dataframe(cls_res.round(4), use_container_width=True)

    st.subheader("Regression Models (Future Price)")
    st.write(f"Best model: **{reg_bundle['name']}**")
    st.dataframe(reg_res.round(4), use_container_width=True)

    st.subheader("Feature Importance (Top 15)")
    g1, g2 = st.columns(2)
    for col, bundle, title in [(g1, cls_bundle, "Classification"), (g2, reg_bundle, "Regression")]:
        imp = get_importance(bundle["model"])
        with col:
            if imp is None:
                st.info("Is model ke liye feature importance available nahi hai.")
            else:
                fig, ax = plt.subplots(figsize=(6, 6))
                imp.plot(kind="barh", ax=ax)
                ax.set_title(f"{title}: {bundle['name']}")
                st.pyplot(fig)