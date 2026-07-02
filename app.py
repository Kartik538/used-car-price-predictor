from pathlib import Path
import pickle

import pandas as pd
import streamlit as st

# ---------------------------------------
# Page Configuration
# ---------------------------------------

st.set_page_config(
    page_title="Used Car Price Predictor",
    page_icon="🚗",
    layout="wide",
)

# ---------------------------------------
# Load Files
# ---------------------------------------

BASE_DIR = Path(__file__).parent

MODEL_PATH = BASE_DIR / "LinearRegressionModel.pkl"
DATA_PATH = BASE_DIR / "Cleaned_Car_data.csv"

with open(MODEL_PATH, "rb") as f:
    model = pickle.load(f)

car = pd.read_csv(DATA_PATH)

# ---------------------------------------
# Model Information
# ---------------------------------------

encoder = model.named_steps["columntransformer"].transformers_[0][1]

car_names = sorted(car["name"].unique())
fuel_types = sorted(car["fuel_type"].unique())

# Mapping car -> company
car_company = (
    car[["name", "company"]]
    .drop_duplicates()
    .set_index("name")["company"]
    .to_dict()
)

# ---------------------------------------
# Header
# ---------------------------------------

st.title("🚗 Used Car Price Prediction")
st.write(
    "Predict the market value of your used car instantlyusing a Machine Learning model trained on thousandsof Indian used-car listings.."
)

# ---------------------------------------
# Sidebar Statistics
# ---------------------------------------

st.sidebar.header("📊 Dataset Statistics")

st.sidebar.metric("Cars", len(car))
st.sidebar.metric("Companies", car["company"].nunique())
st.sidebar.metric("Fuel Types", car["fuel_type"].nunique())
st.sidebar.metric("Oldest Year", int(car["year"].min()))
st.sidebar.metric("Newest Year", int(car["year"].max()))



st.sidebar.divider()

# Display model score
st.sidebar.success("Model Performance")
st.sidebar.metric("R² Score", "≈ 0.92")

# ---------------------------------------
# Input Form
# ---------------------------------------

col1, col2 = st.columns(2)

with col1:

    selected_car = st.selectbox(
        "Select Car",
        car_names
    )

    company = car_company[selected_car]

    st.text_input(
        "Company",
        company,
        disabled=True
    )

    fuel = st.selectbox(
        "Fuel Type",
        fuel_types
    )

with col2:

    year = st.number_input(
        "Manufacturing Year",
        min_value=int(car["year"].min()),
        max_value=2026,
        value=2019,
    )

    kms = st.number_input(
        "Kilometers Driven",
        min_value=0,
        value=30000,
        step=1000,
    )

# ---------------------------------------
# Prediction
# ---------------------------------------
price=None

if st.button("Predict Price", use_container_width=True):

    sample = pd.DataFrame(
        [[
            selected_car,
            company,
            year,
            kms,
            fuel
        ]],
        columns=[
            "name",
            "company",
            "year",
            "kms_driven",
            "fuel_type"
        ]
    )

    price = model.predict(sample)[0]
    
    st.success(f"💰 Estimated Selling Price: ₹ {price:,.0f}")

st.subheader("📋 Prediction Summary")

current_year = 2025
car_age = current_year - year

col1, col2 = st.columns(2)

with col1:
    st.metric("🚗 Car", selected_car)
    st.metric("⛽ Fuel", fuel)
    st.metric("🏢 Company", company)

with col2:
    st.metric("📅 Car Age", f"{car_age} Years")
    st.metric("🛣️ Kilometers", f"{kms:,}")
    if price is not None:
        st.metric("💵 Estimated Price", f"₹ {price:,.0f}")
    else:
        st.metric("💵 Estimated Price", "Not Predicted")

st.info(
    "Prediction is based on historical used-car listings and should be treated as an estimate."
)

st.markdown("---")

st.markdown(
    """
    <div style=' color:gray;'>
        <h4>🚗 Used Car Price Predictor</h4>
        <p>Developed by <b>Kartik Gupta  |</b>
        Machine Learning • Streamlit • Scikit-Learn • Pandas</p>
    </div>
    """,
    unsafe_allow_html=True,
)