import pandas as pd

df = pd.read_csv("data/bengaluru_aqi_raw.csv")
df["Datetime"] = pd.to_datetime(df["Datetime"])
df = df.sort_values(["StationName", "Datetime"]).reset_index(drop=True)

numeric_cols = ["PM2.5", "PM10", "NO2", "CO", "AQI"]
df[numeric_cols] = df.groupby("StationName")[numeric_cols].transform(
    lambda g: g.interpolate(method="linear").bfill().ffill()
)

station_map = {name: idx for idx, name in enumerate(sorted(df["StationName"].unique()))}
df["Station_ID"] = df["StationName"].map(station_map)

df["Hour"] = df["Datetime"].dt.hour
df["DayOfWeek"] = df["Datetime"].dt.dayofweek
df["Month"] = df["Datetime"].dt.month
df["IsWeekend"] = (df["DayOfWeek"] >= 5).astype(int)
df["IsRushHour"] = df["Hour"].apply(lambda h: 1 if (8 <= h <= 11) or (17 <= h <= 21) else 0)

df["AQI_Lag_3h"] = df.groupby("StationName")["AQI"].shift(3)
df["AQI_Lag_24h"] = df.groupby("StationName")["AQI"].shift(24)
df["Target_AQI_Next24h"] = df.groupby("StationName")["AQI"].shift(-24)

df_clean = df.dropna().reset_index(drop=True)
df_clean.to_csv("data/bengaluru_aqi_cleaned.csv", index=False)
print(f"Cleaned dataset saved! Rows: {len(df_clean)} | Stations: {station_map}")
