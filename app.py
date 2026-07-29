import os
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="House Price Prediction System",
    page_icon="🏠",
    layout="wide"
)

# ---------------------- Custom CSS ----------------------
st.markdown("""
<style>
.main {
    padding-top: 1rem;
}
.metric-box {
    background-color:#1f2937;
    padding:15px;
    border-radius:10px;
    text-align:center;
    color:white;
}
.footer{
    text-align:center;
    color:gray;
    margin-top:30px;
}
</style>
""", unsafe_allow_html=True)

# ---------------------- Title ----------------------

st.title("🏠 House Price Prediction System")
st.write("Predict residential house prices using Machine Learning.")

# ---------------------- Sidebar ----------------------

st.sidebar.title("📌 Project Information")

st.sidebar.info("""
**Machine Learning Project**

Algorithm:
- Linear Regression

Dataset:
- Kaggle House Prices Dataset

Features Used:
- Overall Quality
- Living Area
- Garage Capacity
- Garage Area
- Basement Area
- Full Bathrooms
- Year Built
""")

st.sidebar.success("Model Accuracy (R²): 79.5%")

# ---------------------- Model ----------------------

MODEL_PATH = os.path.join("models", "house_price_model.pkl")

if not os.path.exists(MODEL_PATH):
    st.error("Model file not found!")
    st.stop()

model = joblib.load(MODEL_PATH)

# ---------------------- Layout ----------------------

col1, col2 = st.columns(2)

with col1:

    overall = st.slider("Overall Quality",1,10,6)

    area = st.number_input(
        "Ground Living Area (sq ft)",
        min_value=300,
        value=1500
    )

    garagecars = st.slider(
        "Garage Capacity (Cars)",
        0,5,2
    )

    garagearea = st.number_input(
        "Garage Area (sq ft)",
        min_value=0,
        value=500
    )

with col2:

    basement = st.number_input(
        "Basement Area (sq ft)",
        min_value=0,
        value=900
    )

    bathrooms = st.slider(
        "Full Bathrooms",
        0,5,2
    )

    year = st.slider(
        "Year Built",
        1875,
        2025,
        2005
    )

# ---------------------- Prediction ----------------------

if st.button("🔮 Predict House Price", use_container_width=True):

    sample = pd.DataFrame({
        "OverallQual":[overall],
        "GrLivArea":[area],
        "GarageCars":[garagecars],
        "GarageArea":[garagearea],
        "TotalBsmtSF":[basement],
        "FullBath":[bathrooms],
        "YearBuilt":[year]
    })

    prediction = model.predict(sample)[0]

    st.success(f"🏡 Estimated House Price: **${prediction:,.2f}**")

    c1,c2,c3 = st.columns(3)

    with c1:
        st.metric("Model", "Linear Regression")

    with c2:
        st.metric("R² Score","79.5%")

    with c3:
        st.metric("Prediction","Success")

st.markdown("---")

st.markdown(
"""
<div class='footer'>
Developed using ❤️ with Python, Scikit-learn and Streamlit
</div>
""",
unsafe_allow_html=True
)