export interface RoutePoint {
  lat: float;
  lon: float;
}

export type float = number;

export interface VehiclePreset {
  id: string;
  name: string;
  brand: string;
  model: string;
  battery_kwh: number;
  mass_kg: number;
  drag_coefficient: number;
  frontal_area_m2: number;
  rolling_resistance: number;
  drivetrain_efficiency: number;
  regen_efficiency: number;
  aux_power_kw: number;
  is_trained_model: boolean;
  source_notes: string;
  approximate_fields: string[];
}

export interface PredictRequest {
  route_points: RoutePoint[];
  initial_soc: number;
  ambient_temperature: number;
  ac_on: boolean;
  vehicle_id?: string;
  annotations?: {
    duration?: number[];
    distance?: number[];
    speed?: number[];
  };
}

export interface StepArrays {
  distance_km: number[];
  time_s: number[];
  speed_kmh: number[];
  elevation_m: number[];
  grade_pct: number[];
  soc: number[];
  power_kw: number[];
}

export interface PredictResponse {
  steps: StepArrays;
  cumulative_energy_kwh: number;
  total_distance_km: number;
  predicted_range_km: number;
  physics_range_km: number;
  model_range_km?: number | null;
  primary_source: string;
  vehicle_id: string;
  vehicle_name: string;
  vehicle_battery_kwh: number;
  vehicle_note?: string | null;
  final_soc: number;
  efficiency_wh_km: number;
  attention_weights: number[];
  reachable: boolean;
  warnings: string[];
}

export interface HealthResponse {
  status: string;
  model_loaded: boolean;
  scaler_loaded: boolean;
  device: string;
  version: string;
}

const API_BASE_URL = process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000";

export async function getVehicles(): Promise<VehiclePreset[]> {
  const res = await fetch(`${API_BASE_URL}/vehicles`, {
    method: "GET",
    headers: { "Content-Type": "application/json" },
  });
  if (!res.ok) {
    throw new Error(`Failed to load vehicle catalog: HTTP ${res.status}`);
  }
  return res.json();
}

export async function checkHealth(): Promise<HealthResponse> {
  const res = await fetch(`${API_BASE_URL}/health`, {
    method: "GET",
    headers: { "Content-Type": "application/json" },
  });
  if (!res.ok) {
    throw new Error(`Backend health check failed: HTTP ${res.status}`);
  }
  return res.json();
}

export async function predictRoute(request: PredictRequest): Promise<PredictResponse> {
  const res = await fetch(`${API_BASE_URL}/predict`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(request),
  });

  if (!res.ok) {
    let errorDetail = `Prediction failed with status ${res.status}`;
    try {
      const errJson = await res.json();
      if (errJson.detail) {
        if (typeof errJson.detail === "string") {
          errorDetail = errJson.detail;
        } else if (Array.isArray(errJson.detail)) {
          errorDetail = errJson.detail.map((e: any) => e.msg || JSON.stringify(e)).join(", ");
        }
      }
    } catch {
      // fallback to status text
    }
    throw new Error(errorDetail);
  }

  return res.json();
}
