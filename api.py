from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel
import pandas as pd
import numpy as np
import joblib
import requests
import difflib

app = FastAPI(title="Bengaluru Smart City AQI & Traffic API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

bundle = joblib.load("models/best_aqi_model.pkl")
model, features, station_map = bundle["model"], bundle["features"], bundle["station_map"]
df = pd.read_csv("data/bengaluru_aqi_cleaned.csv")

# Comprehensive 115+ Bengaluru Localities & Small Sub-Areas
BENGALURU_AREAS = {
    "Silk Board": (12.9177, 77.6238),
    "BTM Layout": (12.9166, 77.6101),
    "BTM 1st Stage": (12.9189, 77.6122),
    "BTM 2nd Stage": (12.9135, 77.6075),
    "Koramangala": (12.9352, 77.6245),
    "Koramangala 1st Block": (12.9279, 77.6329),
    "Koramangala 4th Block": (12.9344, 77.6264),
    "Koramangala 8th Block": (12.9416, 77.6190),
    "Sony World Junction": (12.9362, 77.6269),
    "Jakkasandra": (12.9255, 77.6366),
    "Ejipura": (12.9422, 77.6267),
    "Madiwala": (12.9226, 77.6174),
    "HSR Layout": (12.9121, 77.6446),
    "HSR Sector 1": (12.9146, 77.6490),
    "HSR Sector 2": (12.9082, 77.6476),
    "Bommanahalli": (12.9030, 77.6242),
    "Hongasandra": (12.8950, 77.6285),
    "Kudlu Gate": (12.8910, 77.6410),
    "Singasandra": (12.8812, 77.6485),
    "Electronic City": (12.8452, 77.6602),
    "Electronic City Phase 1": (12.8452, 77.6602),
    "Electronic City Phase 2": (12.8399, 77.6770),
    "Bommasandra": (12.8165, 77.6930),
    "Attibele": (12.7781, 77.7705),
    "Anekal": (12.7111, 77.6956),
    "Bannerghatta Road": (12.8875, 77.5971),
    "Bilekahalli": (12.9001, 77.6033),
    "Arekere": (12.8855, 77.5968),
    "Hulimavu": (12.8772, 77.6012),
    "Gottigere": (12.8565, 77.5880),
    "Jayanagar": (12.9308, 77.5838),
    "Jayanagar 4th Block": (12.9293, 77.5824),
    "Jayanagar 9th Block": (12.9195, 77.5912),
    "JP Nagar": (12.9063, 77.5857),
    "JP Nagar 6th Phase": (12.9012, 77.5785),
    "JP Nagar 7th Phase": (12.8915, 77.5855),
    "Basavanagudi": (12.9406, 77.5738),
    "Hanumanthanagar": (12.9425, 77.5615),
    "Banashankari": (12.9255, 77.5468),
    "Banashankari 2nd Stage": (12.9261, 77.5655),
    "Banashankari 3rd Stage": (12.9288, 77.5432),
    "Padmanabhanagar": (12.9158, 77.5568),
    "Kumaraswamy Layout": (12.9081, 77.5632),
    "Uttarahalli": (12.9055, 77.5455),
    "Subramanyapura": (12.8935, 77.5450),
    "Girinagar": (12.9395, 77.5458),
    "Hosakerehalli": (12.9252, 77.5355),
    "Rajarajeshwari Nagar": (12.9279, 77.5152),
    "Kengeri": (12.9077, 77.4852),
    "Kengeri Satellite Town": (12.9155, 77.4820),
    "Vijayanagar": (12.9719, 77.5327),
    "Attiguppe": (12.9618, 77.5335),
    "Chandra Layout": (12.9585, 77.5265),
    "Nagarbhavi": (12.9592, 77.5112),
    "Vishweshwaraiah Layout": (12.9665, 77.4885),
    "Ullal": (12.9635, 77.4825),
    "Sunkadakatte": (12.9912, 77.5038),
    "Magadi Road": (12.9755, 77.5350),
    "Kamakshipalya": (12.9845, 77.5245),
    "Basaveshwaranagar": (12.9915, 77.5385),
    "Rajajinagar": (12.9982, 77.5530),
    "Mahalakshmi Layout": (13.0115, 77.5445),
    "Nandini Layout": (13.0155, 77.5345),
    "Goraguntepalya": (13.0285, 77.5405),
    "Yeshwanthpur": (13.0285, 77.5409),
    "Peenya": (13.0285, 77.5197),
    "Peenya 2nd Stage": (13.0225, 77.5085),
    "Jalahalli": (13.0455, 77.5485),
    "Jalahalli Cross": (13.0415, 77.5255),
    "Dasarahalli": (13.0445, 77.5135),
    "Nelamangala": (13.0995, 77.3935),
    "Malleshwaram": (13.0031, 77.5643),
    "Seshadripuram": (12.9915, 77.5755),
    "Sadashivanagar": (13.0068, 77.5812),
    "Mathikere": (13.0334, 77.5640),
    "Sanjaynagar": (13.0345, 77.5785),
    "RT Nagar": (13.0247, 77.5948),
    "Hebbal": (13.0358, 77.5970),
    "Sahakar Nagar": (13.0623, 77.5871),
    "Kodigehalli": (13.0615, 77.5785),
    "Vidyaranyapura": (13.0765, 77.5585),
    "Yelahanka": (13.1007, 77.5963),
    "Yelahanka New Town": (13.0975, 77.5815),
    "Jakkur": (13.0785, 77.6065),
    "Thanisandra": (13.0585, 77.6325),
    "Nagawara": (13.0455, 77.6215),
    "Manyata Tech Park": (13.0458, 77.6205),
    "Hennur": (13.0385, 77.6415),
    "Kalyan Nagar": (13.0225, 77.6415),
    "Kammanahalli": (13.0155, 77.6385),
    "Banaswadi": (13.0105, 77.6515),
    "Devanahalli": (13.2475, 77.7135),
    "Indiranagar": (12.9784, 77.6408),
    "Domlur": (12.9610, 77.6387),
    "Ulsoor": (12.9817, 77.6285),
    "HAL": (12.9605, 77.6685),
    "CV Raman Nagar": (12.9855, 77.6635),
    "Jeevanbheemanagar": (12.9655, 77.6555),
    "Thippasandra": (12.9725, 77.6525),
    "Baiyappanahalli": (12.9908, 77.6525),
    "KR Puram": (13.0012, 77.6961),
    "Ramamurthy Nagar": (13.0165, 77.6785),
    "Tin Factory": (12.9965, 77.6685),
    "Mahadevapura": (12.9935, 77.6873),
    "Hoodi": (12.9922, 77.7159),
    "ITPL": (12.9855, 77.7365),
    "Whitefield": (12.9698, 77.7500),
    "Kadugodi": (12.9985, 77.7605),
    "Brookefield": (12.9654, 77.7185),
    "Kundalahalli": (12.9675, 77.7145),
    "Marathahalli": (12.9591, 77.6974),
    "Kadubeesanahalli": (12.9365, 77.6985),
    "Bellandur": (12.9257, 77.6761),
    "Panathur": (12.9365, 77.7055),
    "Varthur": (12.9395, 77.7435),
    "Sarjapur Road": (12.9105, 77.6850),
    "Kasavanahalli": (12.9055, 77.6765),
    "Haralur": (12.9015, 77.6585),
    "Majestic": (12.9767, 77.5713),
    "MG Road": (12.9756, 77.6066),
    "Brigade Road": (12.9716, 77.6070),
    "Shivajinagar": (12.9857, 77.6057),
    "Frazer Town": (12.9965, 77.6135),
    "Cooke Town": (13.0025, 77.6225),
    "Richmond Town": (12.9655, 77.6015),
    "Shantinagar": (12.9565, 77.5965),
    "Wilson Garden": (12.9485, 77.5955),
    "Chickpet": (12.9695, 77.5765),
    "KR Market": (12.9635, 77.5760),
    "Chamarajpet": (12.9585, 77.5655),
}

# High-bottleneck transit corridors vs. calmer residential layouts
CHOKEPOINTS = {
    "Silk Board", "Hebbal", "KR Puram", "Tin Factory", "Marathahalli",
    "Goraguntepalya", "Bellandur", "Whitefield", "Electronic City", "Majestic", "Sony World Junction"
}

QUIET_RESIDENTIAL = {
    "Banashankari", "Banashankari 2nd Stage", "Banashankari 3rd Stage", "Jayanagar",
    "Jayanagar 4th Block", "Jayanagar 9th Block", "Basavanagudi", "Sadashivanagar",
    "Sahakar Nagar", "Vishweshwaraiah Layout", "Padmanabhanagar", "Girinagar", "Cooke Town"
}

FEATURED_AREAS = [
    "Silk Board", "BTM Layout", "Koramangala", "Whitefield",
    "Hebbal", "Indiranagar", "Electronic City", "Marathahalli",
    "Yeshwanthpur", "Goraguntepalya", "Banashankari 3rd Stage", "HSR Layout"
]

class PredictionRequest(BaseModel):
    junction: str
    hour: int
    minute: int = 0
    is_weekend: int
    pm25: float
    pm10: float
    no2: float
    co: float

def resolve_spelling(user_query: str):
    cleaned = user_query.strip()
    lower_q = cleaned.lower()

    for canonical in BENGALURU_AREAS.keys():
        if lower_q == canonical.lower():
            return canonical, False

    stripped_a = lower_q[:-1] if lower_q.endswith("a") and len(lower_q) > 5 else lower_q
    for canonical in BENGALURU_AREAS.keys():
        if stripped_a == canonical.lower():
            return canonical, True

    lower_map = {name.lower(): name for name in BENGALURU_AREAS.keys()}
    matches = difflib.get_close_matches(lower_q, list(lower_map.keys()), n=1, cutoff=0.60)
    if matches:
        return lower_map[matches[0]], True

    return cleaned, False

def compute_traffic_outlook(area_name: str, hour: int, minute: int, is_weekend: int, no2: float, co: float):
    """Calculates realistic traffic now AND in +30 mins based on actual time & corridor type."""
    def score_at_minute(total_mins: int):
        h = (total_mins // 60) % 24
        m = total_mins % 60
        time_float = h + (m / 60.0)

        # Morning rush (8:00-11:30), Afternoon steady flow (11:30-16:30), Evening rush (16:30-21:30), Late-night freight (21:30-23:45)
        if 8.0 <= time_float <= 11.5:
            rush_intensity = 0.65 + 0.35 * (1.0 - abs(time_float - 9.75) / 1.75)
        elif 11.5 < time_float < 16.5:
            rush_intensity = 0.42
        elif 16.5 <= time_float <= 21.5:
            rush_intensity = 0.70 + 0.30 * (1.0 - abs(time_float - 19.0) / 2.5)
        elif 21.5 < time_float <= 23.75:
            rush_intensity = 0.25 if area_name in CHOKEPOINTS else 0.05
        else:
            rush_intensity = 0.0

        if is_weekend:
            rush_intensity *= 0.65

        if area_name in CHOKEPOINTS:
            zone_offset = 22
        elif area_name in QUIET_RESIDENTIAL:
            zone_offset = -10
        else:
            zone_offset = 6

        emission_factor = min(20, (no2 * 0.35) + (co * 0.01))
        score = int(np.clip(8 + (rush_intensity * 48) + zone_offset + emission_factor, 5, 98))

        if score >= 68:
            label = "High Traffic 🔴"
        elif score >= 38:
            label = "Moderate Traffic 🟡"
        else:
            label = "No Traffic / Clear 🟢"
        return score, label, f"{h:02d}:{m:02d}"

    now_mins = hour * 60 + minute
    next30_mins = now_mins + 30

    now_score, now_label, now_time = score_at_minute(now_mins)
    next_score, next_label, next_time = score_at_minute(next30_mins)
    diff = next_score - now_score

    if diff >= 7:
        trend_note = f"Rising (+{diff} pts) — heavier buildup expected by {next_time}."
    elif diff <= -7:
        trend_note = f"Clearing ({diff} pts) — traffic easing down by {next_time}."
    else:
        trend_note = f"Steady flow ({diff:+d} pts) expected over the next 30 minutes."

    return {
        "traffic_score": now_score,
        "traffic_level": now_label,
        "next30_time": next_time,
        "next30_score": next_score,
        "next30_level": next_label,
        "next30_trend": trend_note,
    }

def predict_for_coords(area_name: str, lat: float, lon: float, hour: int, minute: int, is_weekend: int, corrected_from: str = None):
    sub_df = df[df["StationName"] == area_name] if area_name in df["StationName"].values else df
    pm25 = float(sub_df["PM2.5"].iloc[-1])
    pm10 = float(sub_df["PM10"].iloc[-1])
    no2 = float(sub_df["NO2"].iloc[-1])
    co = float(sub_df["CO"].iloc[-1])
    current_aqi = float(sub_df["AQI"].iloc[-1])

    try:
        aq_host = "air-quality-api." + "open-meteo.com"
        url = (
            f"https://{aq_host}/v1/air-quality?latitude={lat}&longitude={lon}"
            f"&current=pm10,pm2_5,carbon_monoxide,nitrogen_dioxide,us_aqi&timezone=Asia%2FKolkata"
        )
        res = requests.get(url, timeout=4).json()
        curr = res.get("current", {})
        if curr.get("us_aqi") is not None:
            pm25 = float(curr.get("pm2_5") or pm25)
            pm10 = float(curr.get("pm10") or pm10)
            no2 = float(curr.get("nitrogen_dioxide") or no2)
            co = float(curr.get("carbon_monoxide") or co)
            current_aqi = float(curr.get("us_aqi") or current_aqi)
    except Exception:
        pass

    station_id = station_map.get(area_name, 2)
    hourly_forecast = []
    for h in range(24):
        rush_h = 1 if (8 <= h <= 11) or (17 <= h <= 21) else 0
        row = pd.DataFrame([{
            "Station_ID": station_id,
            "PM2.5": pm25, "PM10": pm10, "NO2": no2, "CO": co,
            "Hour": h, "DayOfWeek": 5 if is_weekend else 2, "Month": 12,
            "IsWeekend": is_weekend, "IsRushHour": rush_h,
            "AQI_Lag_3h": current_aqi, "AQI_Lag_24h": current_aqi
        }])[features]
        hourly_forecast.append(round(float(model.predict(row)[0]), 1))

    traffic_info = compute_traffic_outlook(area_name, hour, minute, is_weekend, no2, co)

    return {
        "area": area_name,
        "corrected_from": corrected_from,
        "lat": round(lat, 4),
        "lon": round(lon, 4),
        "current_aqi": round(current_aqi, 1),
        "predicted_aqi": hourly_forecast[hour],
        "pm25": round(pm25, 1),
        "pm10": round(pm10, 1),
        "no2": round(no2, 1),
        "co": round(co, 1),
        "is_rush_hour": bool((8 <= hour <= 11) or (17 <= hour <= 21)),
        "hourly_forecast": hourly_forecast,
        **traffic_info
    }

@app.get("/")
def serve_home():
    return FileResponse("web/index.html")

@app.get("/api/areas-list")
def get_areas_list():
    return {"areas": sorted(list(BENGALURU_AREAS.keys()))}

@app.get("/api/search")
def search_area(q: str, hour: int = 18, minute: int = 0, is_weekend: int = 0):
    raw_query = q.strip()
    resolved_name, was_corrected = resolve_spelling(raw_query)
    corrected_label = raw_query if was_corrected else None

    if resolved_name in BENGALURU_AREAS:
        lat, lon = BENGALURU_AREAS[resolved_name]
        return predict_for_coords(resolved_name, lat, lon, hour, minute, is_weekend, corrected_from=corrected_label)

    osm_host = "nominatim." + "openstreetmap.org"
    osm_url = f"https://{osm_host}/search?q={raw_query},+Bengaluru,+Karnataka&format=json&limit=1"
    try:
        osm_res = requests.get(osm_url, headers={"User-Agent": "BLR-UrbanAI-Project/1.0"}, timeout=5).json()
        if osm_res:
            lat = float(osm_res[0]["lat"])
            lon = float(osm_res[0]["lon"])
            display_name = osm_res[0].get("name") or raw_query.title()
            return predict_for_coords(display_name, lat, lon, hour, minute, is_weekend)
    except Exception:
        pass

    raise HTTPException(status_code=404, detail=f"Area '{raw_query}' not found in Bengaluru.")

@app.get("/api/all-areas")
def get_all_areas(hour: int = 18, minute: int = 0, is_weekend: int = 0):
    all_data = []
    for name in FEATURED_AREAS:
        lat, lon = BENGALURU_AREAS[name]
        all_data.append(predict_for_coords(name, lat, lon, hour, minute, is_weekend))
    return {"areas": all_data, "total_supported": len(BENGALURU_AREAS)}

@app.post("/api/predict")
def predict_custom(req: PredictionRequest):
    is_rush = 1 if (8 <= req.hour <= 11) or (17 <= req.hour <= 21) else 0
    junc_df = df[df["StationName"] == req.junction] if req.junction in station_map else df
    recent_aqi = float(junc_df["AQI"].iloc[-1])
    station_id = station_map.get(req.junction, 2)

    hourly_forecast = []
    for h in range(24):
        rush_h = 1 if (8 <= h <= 11) or (17 <= h <= 21) else 0
        row = pd.DataFrame([{
            "Station_ID": station_id,
            "PM2.5": req.pm25, "PM10": req.pm10, "NO2": req.no2, "CO": req.co,
            "Hour": h, "DayOfWeek": 5 if req.is_weekend else 2, "Month": 12,
            "IsWeekend": req.is_weekend, "IsRushHour": rush_h,
            "AQI_Lag_3h": recent_aqi, "AQI_Lag_24h": recent_aqi
        }])[features]
        hourly_forecast.append(round(float(model.predict(row)[0]), 1))

    traffic_info = compute_traffic_outlook(req.junction, req.hour, req.minute, req.is_weekend, req.no2, req.co)

    return {
        "area": req.junction,
        "predicted_aqi": hourly_forecast[req.hour],
        "is_rush_hour": bool(is_rush),
        "hourly_forecast": hourly_forecast,
        **traffic_info
    }
