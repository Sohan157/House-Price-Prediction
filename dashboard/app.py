import streamlit as st
import joblib
import pandas as pd

# Page Config
st.set_page_config(
    page_title="House Price Prediction",
    page_icon="🏠",
    layout="centered"
)

# Load Model
model = joblib.load("models/house_price_model.pkl")

# Title
st.title("🏠 House Price Prediction")

st.write("Enter House Details")

# Input Fields
col1, col2 = st.columns(2)

with col1:

    area = st.slider(
        "Area (sq ft)",
        500,
        5000,
        1800
    )

    bedrooms = st.slider(
        "Bedrooms",
        1,
        10,
        3
    )

    bathrooms = st.slider(
        "Bathrooms",
        1,
        5,
        2
    )

    parking = st.slider(
        "Parking Spaces",
        0,
        5,
        2
    )

with col2:

    basement = st.slider(
        "Extra Space / Basement Area",
        0,
        3000,
        800
    )

    furnishing = st.slider(
        "Furnishing Quality",
        1,
        10,
        5
    )

    property_age = st.slider(
        "Property Age (Years)",
        0,
        80,
        15
    )

    location = st.slider(
        "Location Rating",
        1,
        10,
        5
    )

# Prediction Button
if st.button("Predict House Price"):

    # Convert age to year
    year_built = 2025 - property_age

    # Prepare input
    input_data = pd.DataFrame([{
        "GrLivArea": area,
        "BedroomAbvGr": bedrooms,
        "FullBath": bathrooms,
        "GarageCars": parking,
        "TotalBsmtSF": basement,
        "OverallQual": furnishing,
        "YearBuilt": year_built,
        "Neighborhood": location
    }])

    # Predict
    prediction = model.predict(input_data)[0]

    # USD to INR
    prediction_inr = prediction * 83

    # Convert to crore
    crore = prediction_inr / 10000000

    # SUCCESS OUTPUT
    st.success(
        f"""
Estimated Residential Property Price

₹ {prediction_inr:,.0f}

(~ ₹ {crore:.2f} Crore)
"""
    )