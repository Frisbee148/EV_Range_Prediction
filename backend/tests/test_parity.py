import os
import pytest
import torch
import pandas as pd
import numpy as np
from app.model import EVRangePINN

DATASET_PATH = "Simulation/output/ev_sumo_dataset_16features.csv"
MODEL_PATH = "backend/artifacts/15_07_model.pth"

@pytest.fixture(scope="module")
def model():
    assert os.path.exists(MODEL_PATH), f"Model checkpoint missing at {MODEL_PATH}"
    m = EVRangePINN(input_size=16)
    ckpt = torch.load(MODEL_PATH, map_location="cpu", weights_only=True)
    m.load_state_dict(ckpt)
    m.eval()
    return m

def test_checkpoint_loaded_and_eval(model):
    assert model is not None
    assert isinstance(model.physics_layer.battery_capacity.item(), float)
    assert round(model.physics_layer.battery_capacity.item(), 1) == 42.2

def test_parity_on_sumo_trips(model):
    assert os.path.exists(DATASET_PATH), f"SUMO dataset missing at {DATASET_PATH}"
    df = pd.read_csv(DATASET_PATH, nrows=5000)

    # Clean inputs as in validate_pinn_with_sumo.ipynb
    X = np.nan_to_num(df.iloc[:, :16].values, nan=0.0)
    X = np.clip(X, -1000.0, 1000.0)
    # Validation notebook used sequence length 1
    X_tensor = torch.tensor(X, dtype=torch.float32).unsqueeze(1)

    with torch.no_grad():
        out_orig = model.original_forward(X_tensor)
        out_fixed = model(X_tensor)

    soc_orig = out_orig["soc"].squeeze(-1).numpy()
    soc_fixed = out_fixed["soc"].squeeze(-1).numpy()

    power_orig = out_orig["power"].squeeze(-1).numpy()
    power_fixed = out_fixed["power"].squeeze(-1).numpy()

    range_orig = out_orig["range"].squeeze(-1).numpy()
    range_fixed = out_fixed["range"].squeeze(-1).numpy()

    # Exact Parity on SOC
    soc_max_diff = float(np.max(np.abs(soc_orig - soc_fixed)))
    assert soc_max_diff < 1e-6, f"SOC differs between passes: max diff = {soc_max_diff}"

    # Exact Parity on Power
    power_max_diff = float(np.max(np.abs(power_orig - power_fixed)))
    assert power_max_diff < 1e-6, f"Power differs between passes: max diff = {power_max_diff}"

    # Range comparison
    range_mean_diff = float(np.mean(np.abs(range_orig - range_fixed)))
    range_max_diff = float(np.max(np.abs(range_orig - range_fixed)))

    print(f"\n[PARITY TEST REPORT]")
    print(f"Evaluated Samples: {len(X)}")
    print(f"SOC Parity:   MAX DIFF = {soc_max_diff:.8f} (EXACT MATCH)")
    print(f"Power Parity: MAX DIFF = {power_max_diff:.8f} kW (EXACT MATCH)")
    print(f"Range Difference (Notebook Bug vs Clean Real Velocity):")
    print(f"  Mean Difference = {range_mean_diff:.4f} km")
    print(f"  Max Difference  = {range_max_diff:.4f} km")
    print(f"  Original Range (mean) = {np.mean(range_orig):.2f} km")
    print(f"  Fixed Range (mean)    = {np.mean(range_fixed):.2f} km")
