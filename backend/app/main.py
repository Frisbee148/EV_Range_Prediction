import os
import sys
from pathlib import Path
import json
import logging
from contextlib import asynccontextmanager
from typing import Dict, Any, List

# Ensure backend directory is in sys.path so 'app' can be imported from any working directory
_backend_dir = Path(__file__).resolve().parent.parent
if str(_backend_dir) not in sys.path:
    sys.path.insert(0, str(_backend_dir))

import torch
import numpy as np
from fastapi import FastAPI, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware

from app.schemas import PredictRequest, PredictResponse, StepArrays, HealthResponse, RoutePoint
from app import features
from app import vehicles
from app.vehicles import VehiclePreset
from app.model import EVRangePINN

# Configure logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("ev_backend")

# Global application state
app_state: Dict[str, Any] = {
    "model": None,
    "scaler_meta": None,
    "device": torch.device("cpu")
}

MODEL_PATH = os.getenv("MODEL_PATH", "backend/artifacts/15_07_model.pth")
SCALER_PATH = os.getenv("SCALER_PATH", "backend/artifacts/scaler.json")
CORS_ORIGINS = os.getenv("CORS_ORIGINS", "http://localhost:3000,http://127.0.0.1:3000").split(",")

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup: Load model and scaler once on CPU
    logger.info("Initializing EV Range Prediction Backend...")
    device = torch.device("cpu")
    app_state["device"] = device

    # Load Model
    model_file = MODEL_PATH if os.path.exists(MODEL_PATH) else str(_backend_dir / "artifacts" / "15_07_model.pth")
    if os.path.exists(model_file):
        logger.info(f"Loading checkpoint from: {model_file}")
        model = EVRangePINN(input_size=16)
        with open(model_file, "rb") as f:
            state_dict = torch.load(f, map_location=device, weights_only=True)
        model.load_state_dict(state_dict)
        model.eval()
        for p in model.parameters():
            p.requires_grad = False
        app_state["model"] = model
        logger.info("Model loaded successfully in eval mode.")
    else:
        logger.warning(f"Checkpoint not found at: {model_file}")

    # Load Scaler metadata
    scaler_file = SCALER_PATH if os.path.exists(SCALER_PATH) else str(_backend_dir / "artifacts" / "scaler.json")
    if os.path.exists(scaler_file):
        logger.info(f"Loading scaler metadata from: {scaler_file}")
        with open(scaler_file, "r", encoding="utf-8") as f:
            app_state["scaler_meta"] = json.load(f)
        logger.info("Scaler metadata loaded successfully.")
    else:
        logger.warning(f"Scaler metadata not found at: {scaler_file}")

    yield

    logger.info("Shutting down EV Range Prediction Backend.")

app = FastAPI(
    title="EV Range Prediction API",
    description="Physics-Informed Neural Network (PINN) EV Range & Power Prediction Backend",
    version="1.0.0",
    lifespan=lifespan
)

# Enable CORS for frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=[origin.strip() for origin in CORS_ORIGINS],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/health", response_model=HealthResponse)
def health_check():
    """Health check endpoint reporting model and artifact status."""
    return HealthResponse(
        status="ok",
        model_loaded=app_state["model"] is not None,
        scaler_loaded=app_state["scaler_meta"] is not None,
        device=str(app_state["device"]),
        version="1.0.0"
    )

@app.get("/vehicles", response_model=List[VehiclePreset])
def get_vehicles():
    """Return catalog of supported vehicle presets with full physical specifications."""
    return vehicles.list_vehicles()

@app.post("/predict", response_model=PredictResponse)
async def predict_route(req: PredictRequest):
    """
    Predict EV range, SOC depletion, and power consumption for a given route.
    Uses PhysicsLayer road-load dynamics and Coulomb counting as the primary ground truth,
    with PINN neural network predictions provided as secondary comparison.
    """
    model: EVRangePINN = app_state.get("model")
    if model is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model is not loaded. Please ensure 15_07_model.pth is in backend/artifacts/."
        )

    MAX_ROUTE_POINTS = 5000
    if len(req.route_points) > MAX_ROUTE_POINTS:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Route exceeds maximum allowed points ({MAX_ROUTE_POINTS}). Please simplify the route."
        )

    # Resolve active vehicle preset
    active_vehicle = vehicles.get_vehicle(req.vehicle_id)

    warnings: List[str] = []

    # 1. Resample route to constant 1 Hz time grid
    time_s, speed_kmh, cum_dist_m, resampled_coords = features.resample_route_to_1hz(
        req.route_points, req.annotations
    )
    N = len(time_s)
    total_dist_km = float(cum_dist_m[-1] / 1000.0)
    total_duration_s = float(time_s[-1])

    # Out of distribution checks
    if total_dist_km > 60.0:
        warnings.append(f"Route distance ({total_dist_km:.1f} km) exceeds typical SUMO training trips (< 8.4 km). Predictions are extrapolations.")
    if total_duration_s > 7200.0:
        warnings.append(f"Route duration ({total_duration_s/60:.0f} min) exceeds 2 hours.")
    if np.max(speed_kmh) > 100.0:
        warnings.append(f"Maximum speed ({np.max(speed_kmh):.1f} km/h) exceeds training distribution maximum (100.15 km/h).")
    if req.ambient_temperature < 15.0 or req.ambient_temperature > 45.0:
        warnings.append(f"Ambient temperature ({req.ambient_temperature:.1f} °C) is outside training distribution (15.0 - 45.0 °C).")

    # 2. Fetch elevation profile from Open-Meteo
    elevations, elev_ok = await features.fetch_elevations(resampled_coords, chunk_size=100)
    if not elev_ok:
        warnings.append("Elevation API temporarily unavailable. Fallen back to flat grade (0.0%).")
    elevations_arr = np.array(elevations)

    # 3. Build 16-feature sequence incorporating vehicle physical parameters
    X_16, accel_ms2, grade_pct = features.build_16_features(
        time_s, speed_kmh, elevations_arr, req.ambient_temperature, cum_dist_m, vehicle=active_vehicle
    )

    if np.max(np.abs(grade_pct)) > 8.0:
        warnings.append(f"Route contains steep road gradient (up to {np.max(np.abs(grade_pct)):.1f}%).")

    # 4. Construct sequence windows (L = 15)
    windows = features.create_sliding_windows(X_16, window_size=15) # [N, 15, 16]

    # 5. Run inference with PyTorch PINN model (secondary comparison)
    batch_size = 512
    all_soc_pred, all_pwr_pred, all_rng_pred, all_attn = [], [], [], []

    with torch.no_grad():
        for i in range(0, N, batch_size):
            batch_x = torch.tensor(windows[i : i + batch_size], dtype=torch.float32)
            out = model(batch_x)
            all_soc_pred.append(out["soc"].squeeze(-1).numpy())
            all_pwr_pred.append(out["power"].squeeze(-1).numpy())
            all_rng_pred.append(out["range"].squeeze(-1).numpy())
            # Attention weights shape: [batch, 15, 1] -> take weight on the current timestep (last step)
            all_attn.append(out["attention_weights"][:, -1, 0].numpy())

    model_soc_pred = np.concatenate(all_soc_pred)
    model_pwr_pred = np.concatenate(all_pwr_pred)
    model_rng_pred = np.concatenate(all_rng_pred)
    attn_weights = np.concatenate(all_attn).tolist()

    # 6. Physical Road-Load Power & Coulomb Counting (Ground Truth)
    v_tensor = torch.tensor(speed_kmh, dtype=torch.float32)
    a_tensor = torch.tensor(accel_ms2, dtype=torch.float32)
    g_tensor = torch.tensor(grade_pct, dtype=torch.float32)
    t_tensor = torch.full_like(v_tensor, req.ambient_temperature)

    p_theo_tensor = model.physics_layer.calculate_theoretical_power(
        v_tensor, a_tensor, g_tensor, t_tensor, ac_on=req.ac_on, vehicle=active_vehicle
    )
    power_kw_series = p_theo_tensor.numpy()

    # Coulomb counting from user-chosen initial SOC using active vehicle battery capacity
    soc_series = np.zeros(N)
    current_soc = req.initial_soc # %
    dt = 1.0 # 1 second time step
    reachable = True
    battery_kwh = active_vehicle.battery_kwh

    for i in range(N):
        soc_series[i] = current_soc
        p_step = power_kw_series[i]
        # Delta SOC = (Power (kW) * dt (s) / (Capacity (kWh) * 3600)) * 100%
        delta_soc_pct = (p_step * dt / (battery_kwh * 3600.0)) * 100.0
        current_soc -= delta_soc_pct
        if current_soc <= 0.0 and reachable:
            current_soc = 0.0
            reachable = False
            warnings.append(f"Insufficient battery charge: Battery depleted to 0% at second {i} ({cum_dist_m[i]/1000.0:.1f} km). Destination unreachable.")

    final_soc = max(round(float(current_soc), 2), 0.0)

    # Net electrical energy consumed from battery (kWh)
    net_energy_kwh = float(np.sum(power_kw_series) * dt / 3600.0)
    # Clamp cumulative energy to non-negative for display if trip was net downhill
    display_energy_kwh = max(net_energy_kwh, 0.0)

    # Route average energy consumption rate (kWh/km and Wh/km)
    if net_energy_kwh > 0.001 and total_dist_km > 0.01:
        route_avg_kwh_per_km = net_energy_kwh / total_dist_km
    else:
        # Nominal vehicle consumption rate if route is negligible distance or net regen
        nominal_wh_km = (active_vehicle.mass_kg / 1300.0) * 140.0
        route_avg_kwh_per_km = nominal_wh_km / 1000.0

    efficiency_wh_km = float(route_avg_kwh_per_km * 1000.0)

    # Physical Range = remaining battery energy / route-average energy per km
    # Remaining energy after the route (or from start if route didn't deplete to 0)
    remaining_energy_kwh = max((final_soc / 100.0) * battery_kwh, 0.0)
    physics_range_km = float(round(remaining_energy_kwh / max(route_avg_kwh_per_km, 0.05), 1))

    # Secondary neural network range for comparison
    model_range_km = float(round(float(np.mean(model_rng_pred)), 1)) if len(model_rng_pred) > 0 else None

    # Vehicle calibration note
    if not active_vehicle.is_trained_model:
        vehicle_note = "Physics-scaled estimate; the neural network was trained on BMW i3 data."
    else:
        vehicle_note = "Calibrated directly against BMW i3 (42.2 kWh) SUMO simulation training data."

    step_arrays = StepArrays(
        distance_km=[round(float(d / 1000.0), 3) for d in cum_dist_m],
        time_s=[round(float(t), 1) for t in time_s],
        speed_kmh=[round(float(s), 2) for s in speed_kmh],
        elevation_m=[round(float(e), 1) for e in elevations_arr],
        grade_pct=[round(float(g), 2) for g in grade_pct],
        soc=[round(float(s), 2) for s in soc_series],
        power_kw=[round(float(p), 2) for p in power_kw_series]
    )

    return PredictResponse(
        steps=step_arrays,
        cumulative_energy_kwh=round(display_energy_kwh, 3),
        total_distance_km=round(total_dist_km, 3),
        predicted_range_km=physics_range_km,
        physics_range_km=physics_range_km,
        model_range_km=model_range_km,
        primary_source="physics_coulomb_counting",
        vehicle_id=active_vehicle.id,
        vehicle_name=active_vehicle.name,
        vehicle_battery_kwh=active_vehicle.battery_kwh,
        vehicle_note=vehicle_note,
        final_soc=final_soc,
        efficiency_wh_km=round(efficiency_wh_km, 1),
        attention_weights=[round(float(w), 4) for w in attn_weights],
        reachable=reachable,
        warnings=warnings
    )
