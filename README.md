# 🚦 BLR UrbanAI: All-Area Bengaluru Traffic & Air Quality Predictive Platform

An end-to-end **Full-Stack Machine Learning Web Application** that forecasts 24-hour Air Quality Index (AQI) trajectories and short-term (**+30 minute**) vehicular congestion across **115+ Bengaluru neighborhoods and sub-areas**—featuring fuzzy spelling auto-correction, real-time environmental sensor ingestion, and interactive diurnal analytics.

---

## ✨ Key Features
* **115+ Bengaluru Locality & Sub-Area Search:** Covers major transit hubs (*Silk Board, Whitefield, Hebbal, Koramangala, Electronic City, Marathahalli*) as well as smaller residential layouts (*Goraguntepalya, Sunkadakatte, Vishweshwaraiah Layout, Banashankari 3rd Stage*), plus an OpenStreetMap Nominatim geocoding fallback.
* **Fuzzy Spelling Auto-Correction:** Automatically resolves typos and Kannada-English suffixes (e.g., `"indiranagara"` → `Indiranagar`, `"koramangla"` → `Koramangala`).
* **Now vs. +30 Minute Traffic Outlook:** Estimates real-time and 30-minute forward congestion (*No Traffic / Clear*, *Moderate Traffic*, *High Traffic*) by combining live vehicular combustion proxies (`NO₂`, `CO`), corridor bottleneck classifications, and Bengaluru rush-hour curves.
* **24-Hour Diurnal AQI Forecast:** Interactive Chart.js trajectory curve and custom sensor simulator backed by a trained regression model.
* **Full-Stack REST API Architecture:** Built with **FastAPI** serving `/api/search`, `/api/all-areas`, and `/api/predict` endpoints to a self-contained dark-mode web frontend.

---

## 📊 Experimental Results (Chronological 80:20 Evaluation)
Evaluated on **10,680 cleaned hourly observations** (ingested from **10,920 raw hourly records** across 5 primary Bengaluru junctions):

| Model | RMSE | MAE | R² Score |
| :--- | :---: | :---: | :---: |
| **Multiple Linear Regression (Best)** | **13.01** | **9.63** | **0.5709** |
| XGBoost Regressor | 17.54 | 13.33 | 0.2201 |
| Random Forest Regressor | 21.36 | 16.29 | -0.1559 |

> **Research Finding:** On a 90-day seasonal transition window (post-monsoon to winter in Bengaluru), Multiple Linear Regression generalizes more reliably across temporal baseline drift than unregularized decision-tree ensembles.

---

## 🏗️ Project Structure
```text
bengaluru-aqi-traffic-predictor/
├── data/
│   ├── bengaluru_aqi_raw.csv          # 10,920 hourly records from Open-Meteo API
│   └── bengaluru_aqi_cleaned.csv      # 10,680 preprocessed rows with rush-hour & lag features
├── models/
│   └── best_aqi_model.pkl             # Serialized winning regression model
├── src/
│   ├── fetch_data.py                  # Automated Open-Meteo Air Quality API collector
│   ├── data_preprocessing.py          # Interpolation, rush-hour flags, & lag engineering
│   └── train_model.py                 # Chronological ML benchmarking script
├── web/
│   └── index.html                     # Responsive dark-mode full-stack frontend (Chart.js)
├── api.py                             # FastAPI REST backend with 115+ area geo-search & +30m traffic engine
├── app.py                             # Alternative Streamlit multi-tab analytics dashboard
├── requirements.txt                   # Python dependencies
├── .gitignore                         # Ignored environment & cache files
└── README.md                          # Project documentation

# 1. Clone the repository
git clone https://github.com
cd bengaluru-aqi-traffic-predictor

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run the ML pipeline (optional — pre-cleaned data & trained model are included)
python src/fetch_data.py
python src/data_preprocessing.py
python src/train_model.py

# 4. Launch the Full-Stack Web Application (FastAPI)
python -m uvicorn api:app --reload
