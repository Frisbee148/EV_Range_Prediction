"""
Vehicle Presets for EV Range and Energy Prediction.
Contains physical parameters for vehicle road-load dynamics,
battery capacity, and drivetrain efficiency.
"""

from typing import Dict, Any, List, Optional
from pydantic import BaseModel, Field

class VehiclePreset(BaseModel):
    id: str = Field(..., description="Unique vehicle identifier")
    name: str = Field(..., description="Display name of the vehicle")
    brand: str = Field(..., description="Manufacturer")
    model: str = Field(..., description="Model name and variant")
    battery_kwh: float = Field(..., description="Total usable/nominal battery capacity in kWh")
    mass_kg: float = Field(..., description="Vehicle curb mass in kg")
    drag_coefficient: float = Field(..., description="Aerodynamic drag coefficient (Cd)")
    frontal_area_m2: float = Field(..., description="Frontal cross-sectional area in m^2")
    rolling_resistance: float = Field(..., description="Tire rolling resistance coefficient (Crr)")
    drivetrain_efficiency: float = Field(..., description="Motor and transmission forward efficiency (eta_drive, 0-1)")
    regen_efficiency: float = Field(..., description="Regenerative braking recovery efficiency (eta_regen, 0-1)")
    aux_power_kw: float = Field(1.2, description="Baseline vehicle electronics / HVAC baseline power in kW")
    is_trained_model: bool = Field(False, description="True if neural network weights were trained on this vehicle")
    source_notes: str = Field(..., description="Data source and spec documentation")
    approximate_fields: List[str] = Field(default_factory=list, description="List of parameters that are estimated/approximated")

# 1. BMW i3 (120 Ah, 2018-2022) - Baseline vehicle used for SUMO PINN training
BMW_I3 = VehiclePreset(
    id="bmw_i3",
    name="BMW i3 (42.2 kWh) [Trained Base]",
    brand="BMW",
    model="i3 120 Ah (42.2 kWh)",
    battery_kwh=42.2,
    mass_kg=1300.0,
    drag_coefficient=0.29,
    frontal_area_m2=2.38,
    rolling_resistance=0.010,
    drivetrain_efficiency=0.85,
    regen_efficiency=0.70,
    aux_power_kw=1.5,
    is_trained_model=True,
    source_notes="BMW AG official technical specifications (120 Ah / 42.2 kWh pack, Cd 0.29, frontal area 2.38 m2, curb mass ~1300 kg). Baseline for SUMO simulation.",
    approximate_fields=[]
)

# 2. Tata Nexon EV (Max / Long Range, 2023-2024)
TATA_NEXON_EV = VehiclePreset(
    id="tata_nexon_ev",
    name="Tata Nexon EV Max (40.5 kWh)",
    brand="Tata Motors",
    model="Nexon EV Long Range",
    battery_kwh=40.5,
    mass_kg=1400.0,
    drag_coefficient=0.32,
    frontal_area_m2=2.45,
    rolling_resistance=0.011,
    drivetrain_efficiency=0.88,
    regen_efficiency=0.72,
    aux_power_kw=1.2,
    is_trained_model=False,
    source_notes="Tata Motors official specifications (40.5 kWh LFP pack, unladen curb weight 1400 kg, PMSM motor). Drag coefficient and frontal area estimated from compact SUV dimensions (1.81m W x 1.61m H).",
    approximate_fields=["drag_coefficient", "frontal_area_m2", "rolling_resistance", "regen_efficiency"]
)

# 3. Tata Tiago EV (Long Range, 2023-2024)
TATA_TIAGO_EV = VehiclePreset(
    id="tata_tiago_ev",
    name="Tata Tiago EV (24 kWh)",
    brand="Tata Motors",
    model="Tiago EV Long Range",
    battery_kwh=24.0,
    mass_kg=1150.0,
    drag_coefficient=0.33,
    frontal_area_m2=2.15,
    rolling_resistance=0.011,
    drivetrain_efficiency=0.87,
    regen_efficiency=0.70,
    aux_power_kw=1.0,
    is_trained_model=False,
    source_notes="Tata Motors official specifications (24.0 kWh pack, unladen curb weight 1150 kg). Hatchback aero drag coefficient and frontal area estimated from dimensions (1.68m W x 1.53m H).",
    approximate_fields=["drag_coefficient", "frontal_area_m2", "rolling_resistance", "regen_efficiency"]
)

# 4. MG ZS EV (Excite / Exclusive, 2022-2024)
MG_ZS_EV = VehiclePreset(
    id="mg_zs_ev",
    name="MG ZS EV (50.3 kWh)",
    brand="MG Motor",
    model="ZS EV Long Range",
    battery_kwh=50.3,
    mass_kg=1620.0,
    drag_coefficient=0.30,
    frontal_area_m2=2.50,
    rolling_resistance=0.0105,
    drivetrain_efficiency=0.89,
    regen_efficiency=0.74,
    aux_power_kw=1.4,
    is_trained_model=False,
    source_notes="MG Motor official technical specs (50.3 kWh prismatic LFP pack, kerb weight 1620 kg, aero rating ~0.30 Cd). Frontal area derived from body dimensions (1.81m W x 1.65m H).",
    approximate_fields=["frontal_area_m2", "rolling_resistance", "regen_efficiency"]
)

# 5. Tesla Model 3 (Standard Range / RWD, 2023-2024)
TESLA_MODEL_3 = VehiclePreset(
    id="tesla_model_3",
    name="Tesla Model 3 RWD (60 kWh)",
    brand="Tesla",
    model="Model 3 Standard Range / RWD",
    battery_kwh=60.0,
    mass_kg=1610.0,
    drag_coefficient=0.219,
    frontal_area_m2=2.22,
    rolling_resistance=0.009,
    drivetrain_efficiency=0.92,
    regen_efficiency=0.80,
    aux_power_kw=1.2,
    is_trained_model=False,
    source_notes="Tesla official specifications & EPA certification records (60.0 kWh LFP pack, 1610 kg curb weight, Cd 0.219, frontal area 2.22 m2, silicon-carbide inverter).",
    approximate_fields=["rolling_resistance"]
)

VEHICLE_CATALOG: Dict[str, VehiclePreset] = {
    BMW_I3.id: BMW_I3,
    TATA_NEXON_EV.id: TATA_NEXON_EV,
    TATA_TIAGO_EV.id: TATA_TIAGO_EV,
    MG_ZS_EV.id: MG_ZS_EV,
    TESLA_MODEL_3.id: TESLA_MODEL_3,
}

DEFAULT_VEHICLE_ID = "bmw_i3"

def get_vehicle(vehicle_id: Optional[str] = None) -> VehiclePreset:
    """Retrieve vehicle preset by ID or return default BMW i3."""
    if not vehicle_id:
        return BMW_I3
    normalized = vehicle_id.strip().lower()
    return VEHICLE_CATALOG.get(normalized, BMW_I3)

def list_vehicles() -> List[VehiclePreset]:
    """Return all available vehicle presets in order."""
    return list(VEHICLE_CATALOG.values())
