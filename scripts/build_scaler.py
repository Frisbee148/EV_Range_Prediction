#!/usr/bin/env python3
"""
build_scaler.py
Recreates and saves feature scaling/normalization parameters and bounds
from Simulation/output/ev_sumo_dataset_16features.csv without modifying any notebooks.
"""

import os
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, MinMaxScaler

def build_scaler(
    dataset_path="Simulation/output/ev_sumo_dataset_16features.csv",
    output_dir="backend/artifacts"
):
    print(f"Loading dataset from: {dataset_path}")
    if not os.path.exists(dataset_path):
        raise FileNotFoundError(f"Dataset not found at {dataset_path}")
    
    df = pd.read_csv(dataset_path)
    
    ordered_features = [
        "velocity_kmh",
        "elevation_grade",
        "road_curvature",
        "ambient_temperature",
        "acceleration_ms2",
        "rolling_resistance_force",
        "aero_drag_force",
        "power_kw_prev",
        "soc_prev",
        "energy_rate_prev",
        "trip_distance_norm",
        "velocity_mean_window",
        "accel_mean_window",
        "power_mean_window",
        "cumulative_energy_used",
        "time_of_day_norm"
    ]
    
    X = df[ordered_features].copy()
    
    # Handle NaNs and infs as done in validate_pinn_with_sumo.ipynb
    X_clean = np.nan_to_num(X.values, nan=0.0, posinf=1e3, neginf=-1e3)
    X_clipped = np.clip(X_clean, -1e3, 1e3)
    
    os.makedirs(output_dir, exist_ok=True)
    
    # Compute per-feature statistics
    feature_stats = {}
    for i, col in enumerate(ordered_features):
        vals = X_clipped[:, i]
        feature_stats[col] = {
            "index": i,
            "min": float(np.min(vals)),
            "max": float(np.max(vals)),
            "mean": float(np.mean(vals)),
            "std": float(np.std(vals)),
            "clip_min": -1000.0,
            "clip_max": 1000.0,
            "nan_fill": 0.0
        }
        
    scaler_metadata = {
        "ordered_features": ordered_features,
        "feature_count": len(ordered_features),
        "dataset_rows": len(df),
        "scaling_strategy": "raw_with_clip_and_nan_fill",
        "notes": (
            "15_07_model.pth was evaluated in validate_pinn_with_sumo.ipynb with raw physical features "
            "using np.nan_to_num(nan=0.0) and clip([-1000, 1000]). No StandardScaler or MinMaxScaler "
            "was applied before input_projection. This scaler JSON stores exact bounds, means, stds, "
            "and nan/clip transforms for parity."
        ),
        "feature_stats": feature_stats
    }
    
    json_path = os.path.join(output_dir, "scaler.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(scaler_metadata, f, indent=2)
    print(f"Saved scaler metadata JSON to: {json_path}")
    
    # Also fit standard and min-max scalers for reference / joblib serialization
    standard_scaler = StandardScaler()
    standard_scaler.fit(X_clipped)
    
    minmax_scaler = MinMaxScaler()
    minmax_scaler.fit(X_clipped)
    
    joblib_path = os.path.join(output_dir, "scaler.joblib")
    joblib.dump({
        "metadata": scaler_metadata,
        "standard_scaler": standard_scaler,
        "minmax_scaler": minmax_scaler
    }, joblib_path)
    print(f"Saved joblib scaler package to: {joblib_path}")
    
    return scaler_metadata

if __name__ == "__main__":
    build_scaler()
