import pandas as pd
import numpy as np
import joblib
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

df = pd.read_csv("data/bengaluru_aqi_cleaned.csv").sort_values("Datetime").reset_index(drop=True)

features = ["Station_ID", "PM2.5", "PM10", "NO2", "CO", "Hour", "DayOfWeek", "Month", "IsWeekend", "IsRushHour", "AQI_Lag_3h", "AQI_Lag_24h"]
X = df[features]
y = df["Target_AQI_Next24h"]

split_idx = int(len(df) * 0.8)
X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]

models = {
    "Linear Regression": LinearRegression(),
    "Random Forest": RandomForestRegressor(n_estimators=100, random_state=42),
    "XGBoost": XGBRegressor(n_estimators=150, learning_rate=0.05, max_depth=5, random_state=42),
}

print("\n=== MODEL RESULTS (COPY THESE FOR YOUR README & IEEE PAPER) ===")
best_model, best_r2 = None, -float("inf")

for name, model in models.items():
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    rmse = np.sqrt(mean_squared_error(y_test, preds))
    mae = mean_absolute_error(y_test, preds)
    r2 = r2_score(y_test, preds)
    print(f"{name:18s} | RMSE: {rmse:.2f} | MAE: {mae:.2f} | R2: {r2:.4f}")
    if r2 > best_r2:
        best_r2, best_model = r2, model

station_map = {name: idx for idx, name in enumerate(sorted(df["StationName"].unique()))}
joblib.dump({"model": best_model, "features": features, "station_map": station_map}, "models/best_aqi_model.pkl")
print("Saved winning model to models/best_aqi_model.pkl!")
