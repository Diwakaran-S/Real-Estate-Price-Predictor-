import streamlit as st
import numpy as np
import pandas as pd

from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, Ridge



st.set_page_config(
    page_title="Real Estate Price Predictor (INR)",
    page_icon="🏠",
    layout="wide"
)

st.title("🏠 Real Estate Price Predictor")
st.markdown("### ML-Based Property Price Estimator")
st.markdown("Estimated price is displayed in **Indian Rupees (₹ Lakhs)**")
st.markdown("---")



@st.cache_resource
def load_model():
    housing = fetch_california_housing()

    X = pd.DataFrame(housing.data, columns=housing.feature_names)
    y = housing.target

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)

    linear_model = LinearRegression()
    linear_model.fit(X_train_scaled, y_train)

    ridge_model = Ridge(alpha=1.0)
    ridge_model.fit(X_train_scaled, y_train)

    return scaler, linear_model, ridge_model


scaler, linear_model, ridge_model = load_model()


# -----------------------------
# Input Section
# -----------------------------
st.subheader("📋 Enter Property Details")

col1, col2 = st.columns(2)

with col1:
    medinc = st.number_input(
        "Median Income of Area (Dataset Unit)",
        min_value=0.0,
        max_value=20.0,
        value=5.0
    )

    houseage = st.number_input(
        "Property Age (Years)",
        min_value=0.0,
        max_value=100.0,
        value=15.0
    )

    averooms = st.number_input(
        "Total Rooms (Count)",
        min_value=1.0,
        max_value=20.0,
        value=5.0
    )

    avebedrms = st.number_input(
        "Number of Bedrooms (Count)",
        min_value=1.0,
        max_value=10.0,
        value=2.0
    )

with col2:
    population = st.number_input(
        "Population in Locality (Number of People)",
        min_value=0.0,
        max_value=50000.0,
        value=1500.0
    )

    aveoccup = st.number_input(
        "Average Occupancy (People per House)",
        min_value=1.0,
        max_value=20.0,
        value=3.0
    )

    latitude = st.number_input(
        "Latitude (Location Coordinate)",
        min_value=32.0,
        max_value=42.0,
        value=34.0
    )

    longitude = st.number_input(
        "Longitude (Location Coordinate)",
        min_value=-125.0,
        max_value=-114.0,
        value=-118.0
    )


model_choice = st.radio(
    "Select Regression Model",
    ["Linear Regression", "Ridge Regression"],
    horizontal=True
)

st.markdown("---")


if st.button(" Predict Property Price"):

    input_data = np.array([[medinc, houseage, averooms, avebedrms,
                            population, aveoccup, latitude, longitude]])

    input_scaled = scaler.transform(input_data)

    if model_choice == "Linear Regression":
        prediction = linear_model.predict(input_scaled)
    else:
        prediction = ridge_model.predict(input_scaled)


    price_lakhs = prediction[0] * 10 

    if price_lakhs < 0:
        price_lakhs = 5 

    st.success(f" Estimated Property Price: ₹ {price_lakhs:,.2f} Lakhs")

    st.info("This is an ML-based estimate scaled for demonstration purposes.")


