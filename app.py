# ============================
# Import Required Libraries
# ============================

import streamlit as st
import joblib
import pandas as pd


# ============================
# Configure the Streamlit Page
# ============================

st.set_page_config(
    page_title="Food Delivery Time Prediction",
    page_icon="🍔",
    layout="centered"
)


# ============================
# Load the Trained Model
# ============================

model = joblib.load("delivery_time_model.pkl")


# ============================
# Sidebar
# ============================

st.sidebar.title("📌 Project Information")

st.sidebar.markdown("### 🤖 Model")
st.sidebar.write("Linear Regression")

st.sidebar.markdown("### 🛠️ Technologies Used")
st.sidebar.write("• Python")
st.sidebar.write("• Pandas")
st.sidebar.write("• Scikit-learn")
st.sidebar.write("• Streamlit")


# ============================
# Application Title
# ============================

st.title("🍔 Food Delivery Time Prediction System")

st.markdown("### Predict the estimated delivery time using Machine Learning.")

st.write("Enter the required details below and click **Predict Delivery Time**.")

st.divider()


# ============================
# User Input Section
# ============================

st.subheader("📋 Delivery Details")

col1, col2 = st.columns(2)

with col1:

    distance = st.number_input(
        "Distance (km)",
        min_value=0.0,
        value=5.0
    )

    weather = st.selectbox(
        "Weather",
        ["Clear", "Foggy", "Rainy", "Windy"]
    )

    traffic = st.selectbox(
        "Traffic Level",
        ["Low", "Medium", "High"]
    )

    preparation_time = st.number_input(
        "Preparation Time (minutes)",
        min_value=0,
        value=15
    )

with col2:

    time_of_day = st.selectbox(
        "Time of Day",
        ["Morning", "Afternoon", "Evening", "Night"]
    )

    vehicle = st.selectbox(
        "Vehicle Type",
        ["Bike", "Scooter"]
    )

    experience = st.number_input(
        "Courier Experience (years)",
        min_value=0.0,
        value=2.0
    )


# ============================
# Encode User Input
# ============================

weather_dict = {
    "Clear": 0,
    "Foggy": 1,
    "Rainy": 2,
    "Windy": 4
}

traffic_dict = {
    "Low": 1,
    "Medium": 2,
    "High": 0
}

time_dict = {
    "Morning": 0,
    "Afternoon": 1,
    "Evening": 2,
    "Night": 3
}

vehicle_dict = {
    "Bike": 0,
    "Scooter": 2
}


# ============================
# Predict Delivery Time
# ============================

st.divider()

if st.button("🚀 Predict Delivery Time", use_container_width=True):

    input_data = pd.DataFrame([[
        distance,
        weather_dict[weather],
        traffic_dict[traffic],
        time_dict[time_of_day],
        vehicle_dict[vehicle],
        preparation_time,
        experience
    ]], columns=[
        "Distance_km",
        "Weather",
        "Traffic_Level",
        "Time_of_Day",
        "Vehicle_Type",
        "Preparation_Time_min",
        "Courier_Experience_yrs"
    ])

    prediction = model.predict(input_data)

    st.success(f"🚚 Estimated Delivery Time: {prediction[0]:.2f} minutes")

    st.info("Prediction generated successfully using the trained Machine Learning model.")


# ============================
# Footer
# ============================

st.divider()

st.caption("Developed by Mansi Awasthi | Machine Learning Project")