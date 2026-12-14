import requests
import streamlit as st
import joblib
from pathlib import Path
import pandas as pd

st.title("✈️ Flight Price Predictor")


BASE = Path(__file__).resolve().parent


@st.cache_resource
def load_model():
    model = joblib.load(BASE / "xgb_price_model.pkl")
    return model


model = load_model()


airline = st.selectbox(
    "Airline", ["SpiceJet", "AirAsia", "Vistara", "GO_FIRST", "Indigo", "Air_India"]
)
source_city = st.selectbox(
    "From", ["Delhi", "Mumbai", "Bangalore", "Kolkata", "Hyderabad", "Chennai"]
)
destination_city = st.selectbox(
    "To", ["Mumbai", "Delhi", "Bangalore", "Kolkata", "Hyderabad", "Chennai"]
)
departure_time = st.selectbox(
    "Departure time",
    ["Early_Morning", "Morning", "Afternoon", "Evening", "Night", "Late_Night"],
)
arrival_time = st.selectbox(
    "Arrival time",
    ["Early_Morning", "Morning", "Afternoon", "Evening", "Night", "Late_Night"],
)
stops = st.selectbox("Stops", [0, 1, 2])
cabin_class = st.selectbox("Class", ["Economy", "Business"])
duration = st.number_input("Duration (hours)", value=2.17)
days_left = st.number_input("Days left", value=1, step=1)

if st.button("Predict"):
    data = {
        "airline": airline,
        "source_city": source_city,
        "departure_time": departure_time,
        "stops": stops,
        "arrival_time": arrival_time,
        "destination_city": destination_city,
        "class": cabin_class,
        "duration": duration,
        "days_left": days_left,
    }

    prediction = model.predict(pd.DataFrame([data]))[0]

    st.write(f"Predicted Flight Price: **₹{float(prediction):,.2f}**")
