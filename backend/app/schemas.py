from typing import List, Optional, Dict, Any
from pydantic import BaseModel, Field, field_validator

class RoutePoint(BaseModel):
    lat: float = Field(..., ge=-90.0, le=90.0, description="Latitude in decimal degrees")
    lon: float = Field(..., ge=-180.0, le=180.0, description="Longitude in decimal degrees")

class PredictRequest(BaseModel):
    route_points: List[RoutePoint] = Field(..., min_length=2, description="Sequence of route coordinates")
    initial_soc: float = Field(80.0, ge=0.0, le=100.0, description="Starting Battery State of Charge (%)")
    ambient_temperature: float = Field(25.0, ge=-40.0, le=60.0, description="Ambient air temperature in Celsius")
    ac_on: bool = Field(False, description="Whether Air Conditioning / Heating is active")
    annotations: Optional[Dict[str, Any]] = Field(None, description="Optional OSRM duration, distance, and speed annotations")

    @field_validator("route_points")
    @classmethod
    def validate_points(cls, v: List[RoutePoint]) -> List[RoutePoint]:
        if len(v) < 2:
            raise ValueError("Route must contain at least 2 coordinate points.")
        if len(v) > 25000:
            raise ValueError("Route is too long (maximum 25,000 points allowed).")
        return v

class StepArrays(BaseModel):
    distance_km: List[float] = Field(..., description="Cumulative distance traveled at each second (km)")
    time_s: List[float] = Field(..., description="Elapsed time at each second (s)")
    speed_kmh: List[float] = Field(..., description="Vehicle speed at each second (km/h)")
    elevation_m: List[float] = Field(..., description="Elevation profile along route (m)")
    grade_pct: List[float] = Field(..., description="Road incline grade at each second (%)")
    soc: List[float] = Field(..., description="Battery State of Charge at each second (%)")
    power_kw: List[float] = Field(..., description="Electrical battery power usage at each second (kW)")

class PredictResponse(BaseModel):
    steps: StepArrays = Field(..., description="Per-second time series telemetry arrays")
    cumulative_energy_kwh: float = Field(..., description="Total battery energy consumed (kWh)")
    total_distance_km: float = Field(..., description="Total trip distance (km)")
    predicted_range_km: float = Field(..., description="Estimated maximum remaining EV range from start (km)")
    final_soc: float = Field(..., description="Predicted battery State of Charge at destination (%)")
    efficiency_wh_km: float = Field(..., description="Average energy consumption efficiency (Wh/km)")
    attention_weights: List[float] = Field(..., description="Model attention weights mapped along the route")
    reachable: bool = Field(..., description="Whether destination can be reached without battery depleting to 0%")
    warnings: List[str] = Field(default_factory=list, description="Operational, weather, or out-of-distribution warnings")

class HealthResponse(BaseModel):
    status: str = "ok"
    model_loaded: bool
    scaler_loaded: bool
    device: str
    version: str = "1.0.0"
