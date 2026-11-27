import sys
from pathlib import Path
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import numpy as np
from fastapi.testclient import TestClient
from backend.app.main import app
import backend.app.features as features

# Mock elevation fetch to avoid external Open-Meteo 429 rate limits
async def mock_fetch_elevations(points, chunk_size=100):
    return [135.0] * len(points), True

features.fetch_elevations = mock_fetch_elevations

def make_linear_route(start_lat, start_lon, end_lat, end_lon, num_points):
    lats = np.linspace(start_lat, end_lat, num_points)
    lons = np.linspace(start_lon, end_lon, num_points)
    return [{"lat": float(lat), "lon": float(lon)} for lat, lon in zip(lats, lons)]

# 2 km in Madurai (~0.018 deg lat)
# 8 km in Madurai (~0.072 deg lat)
route_2km = make_linear_route(9.8825, 78.1380, 9.8825 + 0.018, 78.1380, 20)
route_8km = make_linear_route(9.8825, 78.1380, 9.8825 + 0.072, 78.1380, 60)

test_cases = [
    # Initial SOC sensitivity (2km route)
    {"name": "2km, SOC 20%, i3", "route": route_2km, "soc": 20.0, "temp": 25.0, "ac": False, "veh": "bmw_i3"},
    {"name": "2km, SOC 50%, i3", "route": route_2km, "soc": 50.0, "temp": 25.0, "ac": False, "veh": "bmw_i3"},
    {"name": "2km, SOC 90%, i3", "route": route_2km, "soc": 90.0, "temp": 25.0, "ac": False, "veh": "bmw_i3"},

    # Initial SOC sensitivity (8km route)
    {"name": "8km, SOC 20%, i3", "route": route_8km, "soc": 20.0, "temp": 25.0, "ac": False, "veh": "bmw_i3"},
    {"name": "8km, SOC 50%, i3", "route": route_8km, "soc": 50.0, "temp": 25.0, "ac": False, "veh": "bmw_i3"},
    {"name": "8km, SOC 90%, i3", "route": route_8km, "soc": 90.0, "temp": 25.0, "ac": False, "veh": "bmw_i3"},

    # Vehicle Presets comparison (8km, 80% SOC)
    {"name": "8km, BMW i3 (42.2kWh)", "route": route_8km, "soc": 80.0, "temp": 25.0, "ac": False, "veh": "bmw_i3"},
    {"name": "8km, Tata Tiago (24kWh)", "route": route_8km, "soc": 80.0, "temp": 25.0, "ac": False, "veh": "tata_tiago_ev"},
    {"name": "8km, Tata Nexon (40.5kWh)", "route": route_8km, "soc": 80.0, "temp": 25.0, "ac": False, "veh": "tata_nexon_ev"},
    {"name": "8km, MG ZS EV (50.3kWh)", "route": route_8km, "soc": 80.0, "temp": 25.0, "ac": False, "veh": "mg_zs_ev"},
    {"name": "8km, Tesla Model 3 (60kWh)", "route": route_8km, "soc": 80.0, "temp": 25.0, "ac": False, "veh": "tesla_model_3"},

    # Environmental & AC Impact (BMW i3, 8km, 80% SOC)
    {"name": "8km, i3 w/ AC ON", "route": route_8km, "soc": 80.0, "temp": 25.0, "ac": True, "veh": "bmw_i3"},
    {"name": "8km, i3 w/ AC ON + 42C Hot", "route": route_8km, "soc": 80.0, "temp": 42.0, "ac": True, "veh": "bmw_i3"},
]

print(f"{'Test Case':<30} | {'Dist(km)':<8} | {'Init SOC':<8} | {'Final SOC':<9} | {'Energy(kWh)':<11} | {'Wh/km':<8} | {'Range(km)':<9} | {'Vehicle Note'}")
print("-" * 125)

with TestClient(app) as client:
    for tc in test_cases:
        payload = {
            "route_points": tc["route"],
            "initial_soc": tc["soc"],
            "ambient_temperature": tc["temp"],
            "ac_on": tc["ac"],
            "vehicle_id": tc["veh"]
        }
        response = client.post("/predict", json=payload)
        if response.status_code == 200:
            res = response.json()
            note = res.get('vehicle_note', '')[:30]
            print(f"{tc['name']:<30} | {res['total_distance_km']:<8.3f} | {tc['soc']:<8.1f} | {res['final_soc']:<9.2f} | {res['cumulative_energy_kwh']:<11.3f} | {res['efficiency_wh_km']:<8.1f} | {res['predicted_range_km']:<9.1f} | {note}")
        else:
            print(f"{tc['name']:<30} | ERROR: HTTP {response.status_code} - {response.text}")
