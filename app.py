import streamlit as st
import pandas as pd
import joblib

st.set_page_config(page_title="Crop Yield Predictor", page_icon="🌾", layout="centered")

@st.cache_resource
def load_model():
    return joblib.load("models/crop_yield_model.pkl")

model = load_model()

st.title("🌾 Crop Yield Prediction")
st.write("Estimate expected crop yield (hg/ha) from weather and soil-related inputs.")

col1, col2 = st.columns(2)
with col1:
    area = st.text_input("Country / Area", "Albania")
    item = st.selectbox("Crop", ["Maize", "Potatoes", "Rice, paddy", "Sorghum",
                                  "Soybeans", "Wheat", "Cassava", "Sweet potatoes",
                                  "Plantains and others", "Yams"])
    year = st.number_input("Year", min_value=1990, max_value=2035, value=2024)

with col2:
    rainfall = st.number_input("Average Rainfall (mm/year)", min_value=0.0, value=1200.0)
    pesticides = st.number_input("Pesticides Used (tonnes)", min_value=0.0, value=1000.0)
    avg_temp = st.number_input("Average Temperature (°C)", value=20.0)

if st.button("Predict Yield"):
    years_since_start = year - 1990
    rain_temp_interaction = rainfall * avg_temp
    pesticide_per_mm_rain = pesticides / (rainfall + 1)

    input_df = pd.DataFrame([{
        "Area": area,
        "Item": item,
        "Year": year,
        "average_rain_fall_mm_per_year": rainfall,
        "pesticides_tonnes": pesticides,
        "avg_temp": avg_temp,
        "years_since_start": years_since_start,
        "rain_temp_interaction": rain_temp_interaction,
        "pesticide_per_mm_rain": pesticide_per_mm_rain
    }])

    prediction = model.predict(input_df)[0]
    st.success(f"Predicted Yield: **{prediction:,.2f} hg/ha**")
    st.caption(f"(≈ {prediction/10000:,.2f} tonnes/ha)")
