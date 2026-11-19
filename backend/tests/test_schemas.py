import os
import json
import torch
import asyncio
import pytest
from pydantic import ValidationError

import app.features as features
from app.main import health_check, predict_route, app_state
from app.model import EVRangePINN
from app.schemas import RoutePoint, PredictRequest, PredictResponse, HealthResponse

@pytest.fixture(scope="module", autouse=True)
def init_app():
    model = EVRangePINN(input_size=16)
    ckpt_path = "backend/artifacts/15_07_model.pth"
    if os.path.exists(ckpt_path):
        with open(ckpt_path, "rb") as f:
            model.load_state_dict(torch.load(f, map_location="cpu", weights_only=True))
        model.eval()
        app_state["model"] = model
    scaler_path = "backend/artifacts/scaler.json"
    if os.path.exists(scaler_path):
        with open(scaler_path, "r", encoding="utf-8") as f:
            app_state["scaler_meta"] = json.load(f)

def test_route_point_validation():
    p = RoutePoint(lat=9.88, lon=78.14)
    assert p.lat == 9.88
    assert p.lon == 78.14

    with pytest.raises(ValidationError):
        RoutePoint(lat=100.0, lon=78.14)

    with pytest.raises(ValidationError):
        RoutePoint(lat=9.88, lon=200.0)

def test_predict_request_validation():
    req = PredictRequest(
        route_points=[RoutePoint(lat=9.88, lon=78.14), RoutePoint(lat=9.89, lon=78.15)],
        initial_soc=85.0,
        ambient_temperature=28.0,
        ac_on=True
    )
    assert req.initial_soc == 85.0
    assert len(req.route_points) == 2

    # Insufficient points (< 2)
    with pytest.raises(ValidationError):
        PredictRequest(
            route_points=[RoutePoint(lat=9.88, lon=78.14)],
            initial_soc=80.0
        )

    # Invalid SOC (< 0 or > 100)
    with pytest.raises(ValidationError):
        PredictRequest(
            route_points=[RoutePoint(lat=9.88, lon=78.14), RoutePoint(lat=9.89, lon=78.15)],
            initial_soc=120.0
        )

def test_health_endpoint():
    res = health_check()
    assert isinstance(res, HealthResponse)
    assert res.status == "ok"
    assert res.model_loaded is True
    assert res.scaler_loaded is True

def test_predict_endpoint_success(monkeypatch):
    req = PredictRequest(
        route_points=[
            RoutePoint(lat=9.8872, lon=78.1417),
            RoutePoint(lat=9.8890, lon=78.1430),
            RoutePoint(lat=9.8910, lon=78.1450)
        ],
        initial_soc=80.0,
        ambient_temperature=25.0,
        ac_on=False
    )

    async def mock_fetch(points, chunk_size=100):
        return [135.0] * len(points), True

    monkeypatch.setattr(features, "fetch_elevations", mock_fetch)

    loop = asyncio.new_event_loop()
    try:
        data = loop.run_until_complete(predict_route(req))
    finally:
        loop.close()

    assert isinstance(data, PredictResponse)
    assert data.total_distance_km > 0.0
    assert 0.0 <= data.final_soc <= 100.0
    assert data.predicted_range_km > 0.0
    assert data.reachable is True

    steps = data.steps
    n_steps = len(steps.time_s)
    assert n_steps >= 2
    assert len(steps.distance_km) == n_steps
    assert len(steps.speed_kmh) == n_steps
    assert len(steps.elevation_m) == n_steps
    assert len(steps.grade_pct) == n_steps
    assert len(steps.soc) == n_steps
    assert len(steps.power_kw) == n_steps
    assert len(data.attention_weights) == n_steps
