import pytest
import math
from fastapi.testclient import TestClient
from backend.app.main import app

@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c

def test_health_check_live(client):
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert data["model_loaded"] is True
    assert data["scaler_loaded"] is True

def test_cors_headers(client):
    response = client.options(
        "/predict",
        headers={
            "Origin": "http://localhost:3000",
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "Content-Type"
        }
    )
    assert response.status_code == 200
    assert response.headers.get("access-control-allow-origin") in ["http://localhost:3000", "*"]

def test_e2e_sumo_route_prediction(client):
    # Route in central Madurai SUMO network [9.8825, 78.1380] to [9.8920, 78.1460] (~1.5 km)
    # Generate 15 points along this segment
    lats = [9.8825 + i * (9.8920 - 9.8825) / 14 for i in range(15)]
    lons = [78.1380 + i * (78.1460 - 78.1380) / 14 for i in range(15)]
    route_points = [{"lat": lat, "lon": lon} for lat, lon in zip(lats, lons)]

    payload = {
        "route_points": route_points,
        "initial_soc": 85.0,
        "ambient_temperature": 28.0,
        "ac_on": False
    }

    response = client.post("/predict", json=payload)
    assert response.status_code == 200
    data = response.json()

    assert data["reachable"] is True
    assert data["total_distance_km"] > 1.0
    assert data["predicted_range_km"] > 10.0
    assert data["final_soc"] < 85.0
    assert data["cumulative_energy_kwh"] > 0.0
    assert data["efficiency_wh_km"] > 50.0

    steps = data["steps"]
    assert len(steps["time_s"]) >= 15
    assert len(steps["soc"]) == len(steps["time_s"])
    assert len(steps["power_kw"]) == len(steps["time_s"])
    assert steps["soc"][0] == 85.0
    assert steps["soc"][-1] == data["final_soc"]

def test_failure_route_too_long(client):
    # Route with 10001 points exceeds MAX_ROUTE_POINTS
    huge_route = [{"lat": 9.88, "lon": 78.14}] * 10001
    payload = {
        "route_points": huge_route,
        "initial_soc": 80.0,
        "ambient_temperature": 25.0,
        "ac_on": False
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 400
    assert "Route exceeds maximum allowed points" in response.json()["detail"]

def test_failure_too_few_points(client):
    payload = {
        "route_points": [{"lat": 9.88, "lon": 78.14}],
        "initial_soc": 80.0,
        "ambient_temperature": 25.0,
        "ac_on": False
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 422

def test_failure_bad_coordinates(client):
    payload = {
        "route_points": [{"lat": 95.0, "lon": 78.14}, {"lat": 9.88, "lon": 78.14}],
        "initial_soc": 80.0,
        "ambient_temperature": 25.0,
        "ac_on": False
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 422

def test_failure_soc_out_of_range(client):
    payload = {
        "route_points": [{"lat": 9.88, "lon": 78.14}, {"lat": 9.89, "lon": 78.15}],
        "initial_soc": 110.0,
        "ambient_temperature": 25.0,
        "ac_on": False
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 422

def test_unreachable_due_to_low_soc(client):
    # Long route with barely any charge (0.01% SOC)
    lats = [9.80 + i * 0.01 for i in range(20)]
    lons = [78.10 + i * 0.01 for i in range(20)]
    route_points = [{"lat": lat, "lon": lon} for lat, lon in zip(lats, lons)]

    payload = {
        "route_points": route_points,
        "initial_soc": 0.01,
        "ambient_temperature": 25.0,
        "ac_on": False
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["reachable"] is False
    assert any("Insufficient battery charge" in w for w in data["warnings"])

def test_ood_temperature_warning(client):
    lats = [9.88 + i * 0.001 for i in range(15)]
    lons = [78.14 + i * 0.001 for i in range(15)]
    route_points = [{"lat": lat, "lon": lon} for lat, lon in zip(lats, lons)]

    payload = {
        "route_points": route_points,
        "initial_soc": 80.0,
        "ambient_temperature": 55.0, # Outside SUMO range (15 - 45 C)
        "ac_on": False
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert any("Ambient temperature" in w and "outside training distribution" in w for w in data["warnings"])
