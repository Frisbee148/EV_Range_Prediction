import math
import numpy as np
import httpx
from typing import List, Dict, Any, Tuple, Optional
from app.schemas import RoutePoint

OPEN_METEO_ELEVATION_URL = "https://api.open-meteo.com/v1/elevation"

# Physics constants for default BMW i3
MASS = 1300.0            # kg
GRAVITY = 9.81           # m/s^2
C_RR = 0.01              # rolling resistance
C_D = 0.29               # drag coefficient
FRONTAL_AREA = 2.38      # m^2
AIR_DENSITY = 1.225      # kg/m^3
BATTERY_CAPACITY_KWH = 42.2 # kWh
ROLLING_RESISTANCE_FORCE = MASS * GRAVITY * C_RR # 127.53 N (or 129.492 N with 1320 kg)

def haversine_distance(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Calculate great-circle distance between two points on Earth in meters."""
    R = 6371000.0 # Earth radius in meters
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    delta_phi = math.radians(lat2 - lat1)
    delta_lambda = math.radians(lon2 - lon1)

    a = math.sin(delta_phi / 2.0)**2 + math.cos(phi1) * math.cos(phi2) * math.sin(delta_lambda / 2.0)**2
    c = 2.0 * math.atan2(math.sqrt(a), math.sqrt(1.0 - a))
    return R * c

# In-memory elevation cache keyed by (round(lat, 4), round(lon, 4))
_elevation_cache: Dict[Tuple[float, float], float] = {}

async def fetch_elevations(points: List[Tuple[float, float]], chunk_size: int = 100) -> Tuple[List[float], bool]:
    """
    Fetch elevations from Open-Meteo elevation API in batched chunks with caching.
    Returns (elevations_list, success_flag).
    Falls back to zeros if API call fails or times out.
    """
    if not points:
        return [], True

    # Check cache first
    cached_elevations: List[Optional[float]] = []
    missing_indices: List[int] = []
    missing_points: List[Tuple[float, float]] = []

    for idx, (lat, lon) in enumerate(points):
        key = (round(lat, 4), round(lon, 4))
        if key in _elevation_cache:
            cached_elevations.append(_elevation_cache[key])
        else:
            cached_elevations.append(None)
            missing_indices.append(idx)
            missing_points.append((lat, lon))

    # If all points are in cache, return immediately
    if not missing_points:
        return [float(e) for e in cached_elevations if e is not None], True

    # Fetch missing points
    lats = [p[0] for p in missing_points]
    lons = [p[1] for p in missing_points]
    new_elevations: List[float] = []

    timeout_config = httpx.Timeout(2.0, connect=1.0)
    try:
        async with httpx.AsyncClient(timeout=timeout_config) as client:
            for i in range(0, len(missing_points), chunk_size):
                chunk_lats = lats[i:i + chunk_size]
                chunk_lons = lons[i:i + chunk_size]
                lat_str = ",".join(f"{lat:.5f}" for lat in chunk_lats)
                lon_str = ",".join(f"{lon:.5f}" for lon in chunk_lons)

                try:
                    resp = await client.get(
                        OPEN_METEO_ELEVATION_URL,
                        params={"latitude": lat_str, "longitude": lon_str}
                    )
                    if resp.status_code == 200:
                        data = resp.json()
                        chunk_elev = data.get("elevation", [])
                        for elev_val in chunk_elev:
                            new_elevations.append(float(elev_val) if elev_val is not None else 0.0)
                    else:
                        # Fallback for missing points
                        return [0.0 if e is None else e for e in cached_elevations], False
                except Exception:
                    # If network call fails/times out, immediately fall back
                    return [0.0 if e is None else e for e in cached_elevations], False

        # Save newly fetched elevations to cache and fill missing spots
        for orig_idx, (lat, lon), elev in zip(missing_indices, missing_points, new_elevations):
            key = (round(lat, 4), round(lon, 4))
            _elevation_cache[key] = elev
            cached_elevations[orig_idx] = elev

        return [float(e) for e in cached_elevations if e is not None], True
    except Exception:
        return [0.0 if e is None else e for e in cached_elevations], False

def smooth_array(arr: np.ndarray, window_size: int = 5) -> np.ndarray:
    """Apply rolling boxcar smoothing to reduce sensor/interpolation noise."""
    if len(arr) < window_size:
        return arr
    pad_left = window_size // 2
    pad_right = window_size - 1 - pad_left
    padded = np.pad(arr, (pad_left, pad_right), mode='edge')
    kernel = np.ones(window_size) / window_size
    return np.convolve(padded, kernel, mode='valid')

def resample_route_to_1hz(
    route_points: List[RoutePoint],
    annotations: Optional[Dict[str, Any]] = None
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[Tuple[float, float]]]:
    """
    Resample the route to a constant dt = 1.0 s time grid.
    Returns:
      time_s: [N] array of timestamps (0, 1, 2, ... N-1)
      speed_kmh: [N] array of speeds in km/h
      cum_dist_m: [N] array of cumulative distance in meters
      resampled_coords: [N] list of (lat, lon) coordinates
    """
    pts = [(p.lat, p.lon) for p in route_points]
    n_pts = len(pts)

    # Compute segment distances
    seg_dists_m = [haversine_distance(pts[i][0], pts[i][1], pts[i+1][0], pts[i+1][1]) for i in range(n_pts - 1)]
    total_dist_m = sum(seg_dists_m)

    # Determine segment durations / speeds
    durations = None
    if annotations and "duration" in annotations:
        ann_dur = annotations["duration"]
        if len(ann_dur) == n_pts - 1:
            durations = [max(float(d), 0.1) for d in ann_dur]

    if durations is None:
        # Realistic urban/arterial speed profile (35 km/h average ~ 9.72 m/s)
        default_speed_ms = 9.72
        durations = [max(d / default_speed_ms, 0.5) for d in seg_dists_m]

    total_duration_s = max(int(round(sum(durations))), 2)

    # Cumulative time at each waypoint
    waypoint_times = np.zeros(n_pts)
    for i in range(1, n_pts):
        waypoint_times[i] = waypoint_times[i - 1] + durations[i - 1]

    # Create uniform 1-second grid
    time_grid = np.arange(0, total_duration_s, 1.0)
    if len(time_grid) == 0:
        time_grid = np.array([0.0, 1.0])

    # Interpolate latitude and longitude
    lats = [p[0] for p in pts]
    lons = [p[1] for p in pts]
    interp_lats = np.interp(time_grid, waypoint_times, lats)
    interp_lons = np.interp(time_grid, waypoint_times, lons)
    resampled_coords = list(zip(interp_lats, interp_lons))

    # Compute step-to-step distance along resampled grid
    step_dists_m = np.zeros(len(time_grid))
    for i in range(1, len(time_grid)):
        step_dists_m[i] = haversine_distance(
            interp_lats[i-1], interp_lons[i-1],
            interp_lats[i], interp_lons[i]
        )

    cum_dist_m = np.cumsum(step_dists_m)

    # Speed in m/s = distance per second, converted to km/h
    speed_ms = step_dists_m / 1.0
    speed_kmh = speed_ms * 3.6
    # Smooth speed profile to simulate realistic acceleration
    speed_kmh = smooth_array(speed_kmh, window_size=3)

    return time_grid, speed_kmh, cum_dist_m, resampled_coords

def build_16_features(
    time_s: np.ndarray,
    speed_kmh: np.ndarray,
    elevations_m: np.ndarray,
    ambient_temp: float,
    cum_dist_m: np.ndarray,
    vehicle: Optional[Any] = None
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Construct the exact 16 model features in order.
    Returns:
      X_16: [N, 16] numpy array with exact feature ordering
      accel_ms2: [N] acceleration array
      grade_pct: [N] road grade percentage array
    """
    N = len(time_s)
    v_ms = speed_kmh / 3.6

    # Longitudinal acceleration with smoothing
    accel_raw = np.gradient(v_ms, 1.0)
    accel_ms2 = smooth_array(accel_raw, window_size=3)
    accel_ms2 = np.clip(accel_ms2, -5.0, 5.0)

    # Elevation grade: smooth elevation first, then compute Delta h / Delta d
    elev_smoothed = smooth_array(elevations_m, window_size=5)
    delta_elev = np.gradient(elev_smoothed, 1.0)
    delta_dist = np.maximum(v_ms, 0.5) # avoid division by near-zero at stops
    grade_pct = (delta_elev / delta_dist) * 100.0
    grade_pct = smooth_array(grade_pct, window_size=3)
    grade_pct = np.clip(grade_pct, -20.0, 20.0)

    # Physics forces
    if vehicle is not None:
        mass = getattr(vehicle, 'mass_kg', MASS)
        crr = getattr(vehicle, 'rolling_resistance', C_RR)
        cd = getattr(vehicle, 'drag_coefficient', C_D)
        fa = getattr(vehicle, 'frontal_area_m2', FRONTAL_AREA)
        rolling_force = mass * GRAVITY * crr
        aero_drag = 0.5 * AIR_DENSITY * cd * fa * (v_ms ** 2)
    else:
        rolling_force = 129.492 # constant matching SUMO dataset: 1320 * 9.81 * 0.01
        aero_drag = 0.5 * AIR_DENSITY * C_D * FRONTAL_AREA * (v_ms ** 2)

    # Contextual features
    road_curvature = np.zeros(N)
    temp_array = np.full(N, ambient_temp)

    # Per User Decision 2: features 7, 8, 9, 13, 14 were all 0.0 in training,
    # so we feed training-consistent 0.0 to prevent out-of-distribution neural degradation
    power_kw_prev = np.zeros(N)
    soc_prev = np.zeros(N)
    energy_rate_prev = np.zeros(N)
    power_mean_window = np.zeros(N)
    cumulative_energy_used = np.zeros(N)

    # Normalized trip progress: cumulative distance divided by total trip distance
    total_dist = max(cum_dist_m[-1], 1.0)
    trip_distance_norm = cum_dist_m / total_dist

    # Rolling window averages (window = 10 timesteps, min_periods = 1)
    velocity_mean_window = np.zeros(N)
    accel_mean_window = np.zeros(N)
    for i in range(N):
        start_idx = max(0, i - 9)
        velocity_mean_window[i] = np.mean(v_ms[start_idx : i + 1])
        accel_mean_window[i] = np.mean(accel_ms2[start_idx : i + 1])

    # Time of day norm: elapsed seconds mod 86400 / 86400.0
    time_of_day_norm = (time_s % 86400.0) / 86400.0

    # Build 16-feature matrix in exact order
    X = np.column_stack([
        speed_kmh,              # 0
        grade_pct,              # 1
        road_curvature,         # 2
        temp_array,             # 3
        accel_ms2,              # 4
        np.full(N, rolling_force), # 5
        aero_drag,              # 6
        power_kw_prev,          # 7
        soc_prev,               # 8
        energy_rate_prev,       # 9
        trip_distance_norm,     # 10
        velocity_mean_window,   # 11
        accel_mean_window,      # 12
        power_mean_window,      # 13
        cumulative_energy_used, # 14
        time_of_day_norm        # 15
    ])

    # Apply raw with NaN replacement and clipping (per User Decision 3)
    X_clean = np.nan_to_num(X, nan=0.0, posinf=1e3, neginf=-1e3)
    X_clipped = np.clip(X_clean, -1e3, 1e3)

    return X_clipped, accel_ms2, grade_pct

def create_sliding_windows(X: np.ndarray, window_size: int = 15) -> np.ndarray:
    """
    Construct sliding windows of shape [N, window_size, 16] for sequence modeling.
    For timesteps t < window_size, pads on the left with the initial timestep values.
    """
    N, n_feat = X.shape
    windows = np.zeros((N, window_size, n_feat), dtype=np.float32)

    for i in range(N):
        if i + 1 >= window_size:
            windows[i] = X[i + 1 - window_size : i + 1]
        else:
            # Pad left with row 0
            pad_count = window_size - (i + 1)
            pad_part = np.repeat(X[0:1], pad_count, axis=0)
            real_part = X[0 : i + 1]
            windows[i] = np.vstack([pad_part, real_part])

    return windows
