import streamlit as st
import pandas as pd
import joblib
import plotly.express as px

st.set_page_config(page_title="Bengaluru Traffic & AQI Predictor", layout="wide")
st.title("🚦 Bengaluru Traffic & Air Quality Predictive Dashboard")

bundle = joblib.load("models/best_aqi_model.pkl")
model, features, station_map = bundle["model"], bundle["features"], bundle["station_map"]
df = pd.read_csv("data/bengaluru_aqi_cleaned.csv")

st.sidebar.header("Simulation Controls")
junction = st.sidebar.selectbox("Bengaluru Junction", list(station_map.keys()))
hour = st.sidebar.slider("Hour of Day (0-23)", 0, 23, 18)
day_type = st.sidebar.selectbox("Day Type", ["Weekday", "Weekend"])
pm25 = st.sidebar.slider("Current PM2.5 (µg/m³)", 5.0, 250.0, 55.0)
pm10 = st.sidebar.slider("Current PM10 (µg/m³)", 10.0, 350.0, 95.0)
no2 = st.sidebar.slider("Current NO2 (µg/m³)", 5.0, 150.0, 35.0)
co = st.sidebar.slider("Current CO (µg/m³)", 50.0, 2000.0, 400.0)

is_rush = 1 if (8 <= hour <= 11) or (17 <= hour <= 21) else 0
is_weekend = 1 if day_type == "Weekend" else 0
junc_df = df[df["StationName"] == junction]
recent_aqi = junc_df["AQI"].iloc[-1]

input_df = pd.DataFrame([{
    "Station_ID": station_map[junction],
    "PM2.5": pm25, "PM10": pm10, "NO2": no2, "CO": co,
    "Hour": hour, "DayOfWeek": 5 if is_weekend else 2, "Month": 1,
    "IsWeekend": is_weekend, "IsRushHour": is_rush,
    "AQI_Lag_3h": recent_aqi, "AQI_Lag_24h": recent_aqi
}])[features]

pred_aqi = model.predict(input_df)[0]

c1, c2, c3 = st.columns(3)
c1.metric("Selected Junction", junction)
c2.metric("Traffic Flow", "Peak Rush Hour 🔴" if is_rush else "Normal Flow 🟢")
c3.metric("Predicted Next 24h AQI", f"{pred_aqi:.1f}")

st.subheader(f"Recent 7-Day Hourly AQI Trend — {junction}")
fig = px.line(junc_df.tail(168), x="Datetime", y="AQI")
st.plotly_chart(fig, use_container_width=True)
