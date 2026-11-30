#!/usr/bin/env python3
"""Generate the comprehensive, Colab-hardened EV Range PINN Training & Verification Notebook.

Outputs two identical copies so both the root README Colab badge and `notebooks/` stay in sync:
  - EV_Range_Colab_Verification.ipynb
  - notebooks/EV_Range_Colab_Verification.ipynb
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
TARGETS = [
    ROOT / "EV_Range_Colab_Verification.ipynb",
    ROOT / "notebooks" / "EV_Range_Colab_Verification.ipynb",
]


def md_cell(text: str) -> dict[str, Any]:
    """Create a clean nbformat v4.5 markdown cell."""
    lines = text.strip("\n").splitlines(keepends=True)
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": lines,
    }


def code_cell(code: str) -> dict[str, Any]:
    """Create a clean nbformat v4.5 code cell."""
    lines = code.strip("\n").splitlines(keepends=True)
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": lines,
    }


def build_notebook() -> dict[str, Any]:
    """Construct the full 7-section training, verification, and visualization notebook."""
    cells: list[dict[str, Any]] = []

    # =========================================================================
    # TITLE & OVERVIEW
    # =========================================================================
    cells.append(
        md_cell(
            r"""# Physics-Informed Neural Networks (PINNs) for Multi-Vehicle EV Energy & Range Prediction

Welcome! This notebook is a **complete, end-to-end training, verification, and visualization pipeline** designed for Google Colab (T4/L4/A100 GPU) and local execution. Every code cell contains detailed inline comments and professor-ready explanations so you can walk through both the **machine learning architecture** and the **EV powertrain physics** with confidence.

---

### Quick-Start Instructions (Google Colab)
1. **Enable GPU for Full-Fledged Training:** `Runtime -> Change runtime type -> T4 GPU -> Save`.
   - On **GPU**, `TRAIN_MODE = "auto"` automatically runs **full-fledged training** (`epochs=100`, `batch_size=256`, `patience=15`, `lambda_max=0.01`, matching `configs/training.yaml`).
   - On **CPU**, `TRAIN_MODE = "auto"` automatically enables a safe `fast_cpu` profile (`epochs=5`) with clear runtime warnings so `"Run all"` finishes in minutes instead of hanging (you can set `FORCE_FULL_ON_CPU = True` to override).
2. **Run cells top-to-bottom (`Runtime -> Run all`):** Setup cells auto-detect missing packages without clobbering Colab's preinstalled PyTorch/NumPy/Pandas binaries, preserve `%matplotlib inline` figures, and cache dataset loaders safely even if you re-run sections out of order.

---

### Model & Methodology Cheat-Sheet

| Identifier | Model Family | Physics Coupling | Key Design Purpose |
|---|---|---|---|
| **Base-0** | Analytic Longitudinal Physics | Exact physics equations | First-principles reference baseline (no learnable weights) |
| **Base-1** | Window-Flattened Ridge Regression | Purely linear data fit | Checks whether a linear tabular baseline captures sequential dynamics |
| **Model A** | Pure-Data Stacked LSTM | None ($\lambda = 0$) | Controlled deep-learning baseline (identical weights to Model B) |
| **Model B** | Physics-Informed LSTM (PINN) | $\mathcal{L}_1 + \mathcal{L}_2 + \mathcal{L}_3$ | Enforces SOC-Power conservation, $[0, 1]$ bounds, & monotonicity |
| **Model B+** | Extended-Consistency PINN | $\mathcal{L}_1 + \mathcal{L}_2 + \mathcal{L}_3 + c_r \mathcal{L}_4$ | Couples predicted Range directly to cumulative energy dynamics |
| **Model C** | Attention-Enhanced PINN | Causal Self-Attention + Physics | Adds interpretable multi-step temporal weighting over drive events |

### Notebook Roadmap
1. **Section 1 — Safe Colab Setup, Dependency Audit & GPU Diagnostics**
2. **Section 2 — Multi-Vehicle Dataset Loading, Anti-Leakage Audit & 2×2 EDA Visualizations**
3. **Section 3 — Bug-Fix Verification (`Issue 2` & `Issue 3`), Baselines & `pytest` Suite**
4. **Section 4 — Full-Fledged Training (`Models A, B, B+, C`) & Challenging Sparse+Noisy Regime**
5. **Section 5 — Physical Trajectory Rollouts, Parity Calibration, SOC-Stratified Error & Attention Heatmaps**
6. **Section 6 — Full Benchmark Experiment Suite (`E1`–`E9`) & Complete 9-Experiment Dashboard**
7. **Section 7 — HTML/PDF Report Regeneration & Colab Artifact Bundle Download**"""
        )
    )

    # =========================================================================
    # SECTION 1: SAFE COLAB SETUP, DEPENDENCIES & GPU DIAGNOSTICS
    # =========================================================================
    cells.append(
        md_cell(
            r"""## Section 1: Safe Colab Setup, Dependency Audit & GPU Diagnostics

### Why This Cell Is Written Carefully
- **Zero C-Extension Conflicts:** Google Colab preinstalls GPU-enabled `torch`, `numpy`, `pandas`, `scikit-learn`, and `matplotlib` compiled against specific C/CUDA ABIs. Force-reinstalling or blindly upgrading them with `pip install -U` often triggers binary incompatibility crashes (`numpy.dtype size changed`). Instead, we inspect `importlib.util.find_spec(...)` and **only install packages that are genuinely missing**. We also do **not** install unused packages (`scipy`, `seaborn`).
- **Safe `git pull`:** If you run training in a session and later re-run Cell 1, a bare `git pull --ff-only` would fail if local artifacts (`results/`, `docs/`) changed. Here we check `git status --porcelain` first and wrap network/git operations cleanly.
- **Inline Plotting Fix (`src/evaluation/plots.py`):** In interactive Jupyter/Colab notebooks, `%matplotlib inline` must be enabled **before** any module calls `matplotlib.use("Agg")`. Both the module guard and this setup cell protect the interactive inline backend.

> **How to Explain This to Your Professor:**
> *"Before training, our setup verifies deterministic library versions, hardware acceleration (CUDA vs CPU), and dataset paths without mutating pre-compiled GPU kernels. It also defines idempotent context helpers (`ensure_project_paths`, `ensure_dataset_loaded`) so any experiment section can recover cleanly."*"""
        )
    )

    cells.append(
        code_cell(
            r"""# =============================================================================
# SECTION 1: SAFE ENVIRONMENT SETUP, DEPENDENCY CHECK & SHARED HELPERS
# =============================================================================
import importlib.util
import json
import os
import subprocess
import sys
import warnings
from pathlib import Path

# 1. Detect execution environment (Google Colab vs local Jupyter/Python)
IN_COLAB = "google.colab" in sys.modules or Path("/content").exists()
REPO_URL = "https://github.com/Frisbee148/EV_Range_Prediction.git"

def _find_repo_root() -> Path:
    '''Locate an existing checkout in cwd, parents, or Colab /content.'''
    candidates = [
        Path.cwd(),
        Path.cwd().parent,
        Path("/content/EV_Range_Prediction"),
        Path("/content/EV_Range"),
    ]
    for cand in candidates:
        if (cand / "src").is_dir() and (cand / "configs" / "vehicles.yaml").is_file():
            return cand.resolve()
    return Path.cwd().resolve()

REPO_ROOT = _find_repo_root()

# Clone into /content/EV_Range_Prediction if running fresh on Colab
if not ((REPO_ROOT / "src").is_dir() and (REPO_ROOT / "configs").is_dir()):
    clone_target = Path("/content/EV_Range_Prediction") if Path("/content").exists() else (Path.cwd() / "EV_Range_Prediction")
    print(f"Repository not found locally. Cloning into {clone_target} ...")
    subprocess.run(["git", "clone", "--depth", "1", REPO_URL, str(clone_target)], check=True)
    REPO_ROOT = clone_target.resolve()

os.chdir(REPO_ROOT)
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# Safe optional git sync: ONLY pull if working tree is completely clean
if (REPO_ROOT / ".git").exists():
    try:
        dirty = subprocess.check_output(["git", "status", "--porcelain"], text=True).strip()
        if not dirty:
            subprocess.run(["git", "pull", "--ff-only"], check=True)
            print("Git repository synced cleanly (--ff-only).")
        else:
            print("Local modifications detected; skipping 'git pull' to preserve your files.")
    except Exception as exc:
        print(f"Skipping git pull (offline or diverged branch): {exc}")

# 2. Check dependencies WITHOUT reinstalling Colab's preinstalled binaries
# Format: (import_module_name, pip_package_name)
REQUIRED_PACKAGES = [
    ("numpy", "numpy"),
    ("pandas", "pandas"),
    ("yaml", "pyyaml"),
    ("pytest", "pytest"),
    ("torch", "torch"),
    ("sklearn", "scikit-learn"),
    ("matplotlib", "matplotlib"),
]
missing_pkgs = [pip_name for mod_name, pip_name in REQUIRED_PACKAGES if importlib.util.find_spec(mod_name) is None]
if missing_pkgs:
    print(f"Installing missing packages only: {missing_pkgs}")
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *missing_pkgs])
else:
    print("All core dependencies already installed; zero pip upgrades needed.")

# 3. Activate inline plotting safely BEFORE importing src.evaluation.plots
try:
    ip = get_ipython()  # type: ignore[name-defined]
    if ip is not None:
        ip.run_line_magic("matplotlib", "inline")
except NameError:
    pass  # Running outside IPython (e.g., plain Python script / automated test)

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import yaml

# Consistent publication-ready styling across all charts
plt.rcParams.update(
    {
        "figure.dpi": 120,
        "savefig.dpi": 200,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "legend.frameon": True,
        "legend.framealpha": 0.9,
    }
)

# Project file constants
DATA_CSV = REPO_ROOT / "data" / "processed" / "sumo_most_1hz.csv.gz"
SPLITS_JSON = REPO_ROOT / "data" / "splits" / "trip_splits.json"
VEHICLES_YAML = REPO_ROOT / "configs" / "vehicles.yaml"
TRAIN_CFG_YAML = REPO_ROOT / "configs" / "training.yaml"
NOTEBOOK_RUN_ROOT = Path(
    os.environ.get("EV_NOTEBOOK_RUN_ROOT", str(REPO_ROOT / "results" / "notebook_runs"))
)
NOTEBOOK_PLOTS_DIR = NOTEBOOK_RUN_ROOT / "plots"
NOTEBOOK_PLOTS_DIR.mkdir(parents=True, exist_ok=True)

# 4. Shared idempotent helpers so later cells never break if run out of order
def ensure_project_paths() -> Path:
    '''Ensure working directory and sys.path point to the EV Range repo root.'''
    os.chdir(REPO_ROOT)
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    return REPO_ROOT

def ensure_dataset_loaded(force_reload: bool = False):
    '''Load (and cache) the 1 Hz SUMO dataset, trip splits, and vehicle physics config.'''
    ensure_project_paths()
    from src.data.dataset import load_trip_splits
    from src.data.splits import assert_no_leakage
    from src.vehicles import load_all_vehicles

    g = globals()
    if force_reload or "df" not in g or g["df"] is None:
        if not DATA_CSV.is_file():
            build_script = REPO_ROOT / "scripts" / "build_sumo_dataset.py"
            if build_script.is_file():
                print("Processed dataset missing; building from SUMO scenarios...")
                subprocess.check_call([sys.executable, str(build_script)])
            else:
                raise FileNotFoundError(f"Dataset not found at {DATA_CSV}")
        g["df"] = pd.read_csv(DATA_CSV)

    if force_reload or "splits" not in g or g["splits"] is None:
        if not SPLITS_JSON.is_file():
            raise FileNotFoundError(f"Split manifest not found at {SPLITS_JSON}")
        g["splits"] = load_trip_splits(SPLITS_JSON)

    assert_no_leakage(g["splits"])

    if force_reload or "vehicles" not in g or g["vehicles"] is None:
        g["vehicles"] = load_all_vehicles(VEHICLES_YAML)

    return g["df"], g["splits"], g["vehicles"]

# Hardware & Environment Summary
gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU only (no CUDA GPU detected)"
vram_gb = (torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)) if torch.cuda.is_available() else 0.0
env_summary = {
    "repo_root": str(REPO_ROOT),
    "in_colab": IN_COLAB,
    "python": sys.version.split()[0],
    "torch": torch.__version__,
    "cuda_available": torch.cuda.is_available(),
    "accelerator": f"{gpu_name} ({vram_gb:.1f} GB VRAM)" if torch.cuda.is_available() else gpu_name,
    "cpu_cores": os.cpu_count(),
    "matplotlib_backend": matplotlib.get_backend(),
}
print("\n=== Environment & Hardware Diagnostics ===")
for k, v in env_summary.items():
    print(f"  {k:20s}: {v}")
"""
        )
    )

    # =========================================================================
    # SECTION 2: DATASET LOADING, ANTI-LEAKAGE AUDIT & 2x2 EDA VISUALIZATIONS
    # =========================================================================
    cells.append(
        md_cell(
            r"""## Section 2: Multi-Vehicle Dataset Loading, Anti-Leakage Audit & Exploratory Data Analysis (EDA)

### Dataset Architecture & Longitudinal EV Physics
The benchmark contains **240 continuous 600-second driving trips sampled at $1\text{ Hz}$** ($144{,}000$ timesteps across $29$ columns), covering **4 distinct EV classes** across **3 driving regimes** (`urban`, `arterial`, `highway`):

1. **Instantaneous Wheel Power** (Newton's 2nd Law + Aerodynamic Drag + Rolling Resistance + Road Grade):
   $$P_{\text{wheel}}(t) = v(t)\left[m \lambda_{\text{rot}} a(t) + m g \left(\sin\theta(t) + C_{rr}\cos\theta(t)\right) + \frac{1}{2}\rho C_d A\, v(t)^2\right]$$
2. **Asymmetric Battery Power Draw** (Propulsion loss vs. Capped Regenerative Braking):
   $$P_{\text{batt}}(t) = \begin{cases} P_{\text{aux}} + \dfrac{P_{\text{wheel}}(t)}{\eta_{\text{dt}}} & P_{\text{wheel}}(t) \ge 0 \quad (\text{traction}) \\[6pt] P_{\text{aux}} + \eta_{\text{rg}}\max\!\left(P_{\text{wheel}}(t), -P_{\text{regen,max}}\right) & P_{\text{wheel}}(t) < 0 \quad (\text{regen recovery}) \end{cases}$$
3. **True Remaining Range (`range_b_m`, Definition B):** Evaluates remaining usable battery energy divided by the trip's realized energy-consumption efficiency $\bar{e}_{\text{trip}}$, giving a stable, noise-free ground-truth trajectory across the full 600 s trip.

### Anti-Leakage Discipline
Sliding windows (`T_seq=60 s`, `stride=5 s`) overlap heavily within a single trip. Splitting *windows* randomly would leak $t+1\dots t+59$ frames of a test trip into training. We strictly enforce **trip-level stratified splitting (`168 train / 36 val / 36 test`, i.e., `70% / 15% / 15%`)** and verify `assert_no_leakage(splits)` (zero shared `trip_id` across splits).

> **How to Explain This to Your Professor:**
> *"Our dataset models four diverse EVs—from a lightweight 22 kWh-class BMW i3 city car to a heavy 75 kWh-class Tesla Model X SUV—using SUMO traffic trajectories combined with EPA road-load parameters. Because adjacent 1 Hz windows overlap by 92%, splitting by trip rather than by window guarantees zero temporal data leakage between training and test evaluation."*"""
        )
    )

    cells.append(
        code_cell(
            r"""# =============================================================================
# SECTION 2A: LOAD DATASET, AUDIT SPLITS & SUMMARIZE VEHICLE PHYSICS CONFIG
# =============================================================================
from pathlib import Path
import numpy as np
import pandas as pd

# Out-of-order guard: works even if user jumps straight to Section 2 after Section 1
df, splits, vehicles = ensure_dataset_loaded()

print(f"Dataset shape         : {df.shape[0]:,} rows x {df.shape[1]} columns")
print(f"Unique trips total    : {df['trip_id'].nunique()}")
print(f"Null / NaN entries    : {int(df.isna().sum().sum())}")
print(
    "Trip split counts     :",
    f"Train={len(splits['train'])} ({100*len(splits['train'])/240:.1f}%), "
    f"Val={len(splits['val'])} ({100*len(splits['val'])/240:.1f}%), "
    f"Test={len(splits['test'])} ({100*len(splits['test'])/240:.1f}%)"
)

# Confirm zero trip overlap across Train / Val / Test
tr_set, va_set, te_set = set(splits["train"]), set(splits["val"]), set(splits["test"])
assert len(tr_set & va_set) == 0 and len(tr_set & te_set) == 0 and len(va_set & te_set) == 0
print("Anti-leakage check    : PASSED (0 overlapping trips across train/val/test)")

# Build clean vehicle physics summary table directly from configs/vehicles.yaml
veh_rows = []
for vid, v in vehicles.items():
    veh_rows.append(
        {
            "Vehicle ID": vid,
            "Display Name": v.display_name,
            "Mass (kg)": round(v.mass_kg, 1),
            "Usable Pack (kWh)": round(v.e_usable_j / 3.6e6, 2),
            "Cd": v.drag_coefficient,
            "Area (m^2)": v.frontal_area_m2,
            "C_rr": round(v.rolling_resistance, 5),
            "eta_dt": v.eta_dt,
            "eta_rg": v.eta_rg,
            "Aux Base (W)": v.p_aux_base_w,
        }
    )
veh_table = pd.DataFrame(veh_rows)
print("\n=== Vehicle Physics Parameters (configs/vehicles.yaml) ===")
print(veh_table.to_string(index=False))

# Scenario distribution across timesteps
print("\n=== Driving Regime Distribution ===")
regime_summary = (
    df.groupby("scenario")
    .agg(
        trips=("trip_id", "nunique"),
        mean_speed_kmh=("speed_mps", lambda s: s.mean() * 3.6),
        max_speed_kmh=("speed_mps", lambda s: s.max() * 3.6),
        mean_p_batt_kw=("p_batt_w", lambda s: s.mean() / 1000.0),
        mean_range_km=("range_b_m", lambda s: s.mean() / 1000.0),
    )
    .round(2)
)
print(regime_summary.to_string())
"""
        )
    )

    cells.append(
        code_cell(
            r"""# =============================================================================
# SECTION 2B: 2x2 EXPLORATORY DATA ANALYSIS (EDA) VISUALIZATIONS
# =============================================================================
df, splits, vehicles = ensure_dataset_loaded()

SHORT_VEH_NAME = {
    "bmw_i3_60ah": "BMW i3\n(60 Ah)",
    "ford_focus_ev_2016": "Ford Focus\nEV (2016)",
    "chevy_bolt_ev_2023": "Chevy Bolt\nEV (2023)",
    "tesla_model_x_75d_2016": "Tesla Model X\n75D (2016)",
}
VEH_ORDER = ["bmw_i3_60ah", "ford_focus_ev_2016", "chevy_bolt_ev_2023", "tesla_model_x_75d_2016"]
VEH_COLORS = ["#2563eb", "#0d9488", "#d97706", "#7c3aed"]

fig, axes = plt.subplots(2, 2, figsize=(15, 10), constrained_layout=True)

# --- Panel 1 (Top-Left): 1 Hz Sample Test Trip Profile (Speed, Power & Regen, SOC) ---
ax1 = axes[0, 0]
highway_test_trips = [t for t in splits["test"] if "__highway__" in t]
sample_trip_id = sorted(highway_test_trips)[0] if highway_test_trips else sorted(splits["test"])[0]
trip_df = df[df["trip_id"] == sample_trip_id].sort_values("timestamp").reset_index(drop=True)

t_sec = trip_df["timestamp"].to_numpy()
speed_kmh = trip_df["speed_mps"].to_numpy() * 3.6
p_kw = trip_df["p_batt_w"].to_numpy() / 1000.0
soc_pct = trip_df["soc"].to_numpy() * 100.0

l1, = ax1.plot(t_sec, speed_kmh, color="#1e3a8a", lw=1.5, label="Speed (km/h)")
ax1.set_xlabel("Time in Trip (s)")
ax1.set_ylabel("Speed (km/h)", color="#1e3a8a")
ax1.tick_params(axis="y", labelcolor="#1e3a8a")

ax1_p = ax1.twinx()
ax1_p.spines["top"].set_visible(False)
l2, = ax1_p.plot(t_sec, p_kw, color="#dc2626", lw=1.0, alpha=0.85, label="Battery Power (kW)")
# Shade traction (>0 kW) vs regenerative braking (<0 kW) physically
ax1_p.fill_between(t_sec, 0, p_kw, where=(p_kw >= 0), color="#ef4444", alpha=0.18, label="Traction Draw (+)")
ax1_p.fill_between(t_sec, 0, p_kw, where=(p_kw < 0), color="#10b981", alpha=0.30, label="Regen Recovery (-)")
ax1_p.axhline(0.0, color="#64748b", ls="--", lw=0.8)
ax1_p.set_ylabel("Battery Power (kW)", color="#b91c1c")
ax1_p.tick_params(axis="y", labelcolor="#b91c1c")

ax1.set_title(f"1 Hz Sample Test Trip Profile ({sample_trip_id})")
lines1, labels1 = ax1.get_legend_handles_labels()
lines2, labels2 = ax1_p.get_legend_handles_labels()
ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper right", fontsize=8)

# --- Panel 2 (Top-Right): True Range (Definition B) Distribution by Vehicle ---
ax2 = axes[0, 1]
box_data = [df.loc[df["vehicle_id"] == vid, "range_b_m"].to_numpy() / 1000.0 for vid in VEH_ORDER]
bp = ax2.boxplot(
    box_data,
    patch_artist=True,
    showfliers=False,
    medianprops={"color": "#0f172a", "linewidth": 2.0},
)
for patch, c in zip(bp["boxes"], VEH_COLORS):
    patch.set_facecolor(c)
    patch.set_alpha(0.65)
# Compatible with Matplotlib 3.5 through 3.11+ (avoids deprecated labels= / tick_labels=)
ax2.set_xticks(list(range(1, len(VEH_ORDER) + 1)))
ax2.set_xticklabels([SHORT_VEH_NAME[v] for v in VEH_ORDER], fontsize=9)
for i, arr in enumerate(box_data, start=1):
    med = float(np.median(arr))
    ax2.text(i, med + 8, f"med: {med:.0f} km", ha="center", va="bottom", fontsize=8, fontweight="bold")
ax2.set_ylabel("Remaining Range B (km)")
ax2.set_title("Remaining Range Spread Across All 4 EV Classes (Outliers Hidden)")

# --- Panel 3 (Bottom-Left): Operating Envelopes by Driving Regime ---
ax3 = axes[1, 0]
regimes = ["urban", "arterial", "highway"]
mean_spd = [df.loc[df["scenario"] == r, "speed_mps"].mean() * 3.6 for r in regimes]
mean_pos_kw = [df.loc[(df["scenario"] == r) & (df["p_batt_w"] >= 0), "p_batt_w"].mean() / 1000.0 for r in regimes]
mean_reg_kw = [abs(df.loc[(df["scenario"] == r) & (df["p_batt_w"] < 0), "p_batt_w"].mean()) / 1000.0 for r in regimes]

x_reg = np.arange(len(regimes))
w = 0.25
b1 = ax3.bar(x_reg - w, mean_spd, width=w, color="#2563eb", label="Mean Speed (km/h)")
b2 = ax3.bar(x_reg, mean_pos_kw, width=w, color="#ef4444", label="Mean Traction Power (kW)")
b3 = ax3.bar(x_reg + w, mean_reg_kw, width=w, color="#10b981", label="Mean |Regen| Power (kW)")
for bars in (b1, b2, b3):
    for bar in bars:
        h = bar.get_height()
        ax3.text(bar.get_x() + bar.get_width() / 2.0, h + 1.0, f"{h:.1f}", ha="center", va="bottom", fontsize=8)
ax3.set_xticks(x_reg)
ax3.set_xticklabels([r.capitalize() for r in regimes])
ax3.set_ylabel("Magnitude (km/h or kW)")
ax3.set_title("Driving Regime Physics: Speed vs Traction & Regen Demand")
ax3.legend(fontsize=8.5)

# --- Panel 4 (Bottom-Right): Stratified Anti-Leakage Split Audit (Train / Val / Test) ---
ax4 = axes[1, 1]
split_map = {}
for sname in ("train", "val", "test"):
    for tid in splits[sname]:
        split_map[tid] = sname
trip_meta = df[["trip_id", "vehicle_id", "scenario"]].drop_duplicates().copy()
trip_meta["split"] = trip_meta["trip_id"].map(split_map)

y_labels = []
tr_counts, va_counts, te_counts = [], [], []
for vid in VEH_ORDER:
    for reg in regimes:
        sub = trip_meta[(trip_meta["vehicle_id"] == vid) & (trip_meta["scenario"] == reg)]
        y_labels.append(f"{vid.split('_')[0].upper()} | {reg}")
        tr_counts.append(int((sub["split"] == "train").sum()))
        va_counts.append(int((sub["split"] == "val").sum()))
        te_counts.append(int((sub["split"] == "test").sum()))

y_pos = np.arange(len(y_labels))
tr_arr, va_arr, te_arr = np.array(tr_counts), np.array(va_counts), np.array(te_counts)
ax4.barh(y_pos, tr_arr, color="#2563eb", label="Train (70% = 168 trips)")
ax4.barh(y_pos, va_arr, left=tr_arr, color="#f59e0b", label="Val (15% = 36 trips)")
ax4.barh(y_pos, te_arr, left=tr_arr + va_arr, color="#10b981", label="Test (15% = 36 trips)")
ax4.set_yticks(y_pos)
ax4.set_yticklabels(y_labels, fontsize=8)
ax4.invert_yaxis()
ax4.set_xlabel("Number of 600 s Trips")
ax4.set_title("Stratified Trip-Level Split Audit (Zero Temporal Window Leakage)")
ax4.legend(loc="lower right", fontsize=8)

fig.suptitle("Multi-Vehicle EV Dataset Exploratory Data Analysis (240 Trips, 144,000 Rows @ 1 Hz)", fontsize=13, fontweight="bold")
eda_path = NOTEBOOK_PLOTS_DIR / "sec2_eda_overview.png"
fig.savefig(eda_path, bbox_inches="tight")
plt.show()
print(f"Saved EDA figure -> {eda_path}")
"""
        )
    )

    # =========================================================================
    # SECTION 3: BUG-FIX VERIFICATION, BASELINES & PYTEST SUITE
    # =========================================================================
    cells.append(
        md_cell(
            r"""## Section 3: Bug-Fix Verification, Physics/ML Baselines & Automated `pytest` Suite

### Three Verified Engineering Fixes Demonstrated Live
1. **Bug Fix 1 (`src/data/splits.py` — Stratified Proportional Split Allocation):** A naive `int(n * 0.70)` + `int(n * 0.15)` split assigning all rounding remainder to `test` distorts small strata. The fixed implementation uses largest-remainder proportional rounding so each vehicle keeps exact `42 / 9 / 9` (`70% / 15% / 15%`) balance across `train / val / test`.
2. **Bug Fix 2 (`src/models/lstm.py` & `src/evaluation/evaluate.py` — Trip-Level Definition B `Base-0` API):**
   - `AnalyticPhysicsBaseline.predict(..., trip_frames=test_trip_df)` requires a concatenated `pd.DataFrame` indexed by `trip_id` (not a `dict`), and passing it accurately computes Definition B trip-level residual energy-to-empty (`~0.001 km` MAE) vs. window-only Definition A approximation (`trip_frames=None`, which incurs huge error whenever a 60 s window is unrepresentative of the whole trip, e.g., steep uphill or extended standstill).
3. **Bug Fix 3 (`src/evaluation/plots.py` & Notebook Calling Convention):** Previously `evaluate_baselines(...)` was called with mismatched arguments (`PreparedSplits` instead of `train_windows, test_windows, vehicles_yaml`), invalid `dict` type for `test_trip_frames`, wrong dict nesting (`m['range_mae_km']` instead of `m['metrics']['range_mae_km']`), and unconditional `matplotlib.use("Agg")` that silenced inline figures.

> **How to Explain This to Your Professor:**
> *"Before trusting neural network numbers, we validate our data splitter, baseline APIs, and unit tests. Notice how passing trip-level physics (`Base-0 Def B`) achieves ~0.001 km error—confirming our ground-truth physics equations match our analytic baseline—whereas window-only physics (`Base-0 Def A`) and linear Ridge Regression (`Base-1`) struggle substantially, motivating non-linear sequence modeling."*"""
        )
    )

    cells.append(
        code_cell(
            r"""# =============================================================================
# SECTION 3A: VERIFY ISSUE 3 & ISSUE 2 FIXES + BASELINE COMPARISON VISUALIZATION
# =============================================================================
df, splits, vehicles = ensure_dataset_loaded()

from src.data.dataset import prepare_datasets
from src.data.splits import trip_level_split
from src.evaluation.evaluate import evaluate_baselines

# --- 1. Issue 3 Verification: Proportional Split Allocation per Stratum ---
rng = np.random.default_rng(42)
trip_keys = df[["trip_id", "vehicle_id", "scenario"]].drop_duplicates().reset_index(drop=True)
fixed_splits = trip_level_split(trip_keys, rng=rng, train_frac=0.70, val_frac=0.15)

def _count_by_vehicle(split_dict: dict) -> dict:
    rev = {tid: s for s, tids in split_dict.items() for tid in tids}
    meta = trip_keys.copy()
    meta["split"] = meta["trip_id"].map(rev)
    out = {}
    for vid in sorted(meta["vehicle_id"].unique()):
        sub = meta[meta["vehicle_id"] == vid]
        out[vid] = {s: int((sub["split"] == s).sum()) for s in ("train", "val", "test")}
    return out

actual_alloc = _count_by_vehicle(splits)
test_demo_alloc = _count_by_vehicle(fixed_splits)
print("Issue 3 Check — Stratified Split Counts per Vehicle (60 trips each):")
for vid in sorted(actual_alloc):
    print(f"  {vid:24s} -> dataset splits: {actual_alloc[vid]} | proportional test: {test_demo_alloc[vid]}")

# --- 2. Build Canonical Windows for E1 (T_seq=60, stride=5) ---
prepared_e1 = prepare_datasets(
    df,
    splits,
    t_seq=60,
    stride=5,
    ablation_fraction=1.0,
    soc_k=1,
    noise_enabled=False,
)
print(
    f"\nWindow tensors prepared -> Train: {len(prepared_e1.train_dataset):,}, "
    f"Val: {len(prepared_e1.val_dataset):,}, Test: {len(prepared_e1.test_dataset):,} windows "
    f"(x_dyn={prepared_e1.train_dataset.windows.x_dyn.shape}, x_stat={prepared_e1.train_dataset.windows.x_stat.shape})"
)

# --- 3. Issue 2 Verification: evaluate_baselines with pd.DataFrame (Def B) vs None (Def A) ---
test_trip_df = df[df["trip_id"].isin(set(splits["test"]))].copy()

# FIXED API call: pass train_windows, test_windows, vehicles_yaml, AND test_trip_frames=pd.DataFrame
baselines_def_b = evaluate_baselines(
    prepared_e1.train_dataset.windows,
    prepared_e1.test_dataset.windows,
    vehicles_yaml=VEHICLES_YAML,
    ridge_alpha=1.0,
    test_trip_frames=test_trip_df,
)
# Window-only Definition A comparison (test_trip_frames=None)
baselines_def_a = evaluate_baselines(
    prepared_e1.train_dataset.windows,
    prepared_e1.test_dataset.windows,
    vehicles_yaml=VEHICLES_YAML,
    ridge_alpha=1.0,
    test_trip_frames=None,
)

# Print verified metrics cleanly using exact nested key m["metrics"][...]
baseline_rows = []
for label, res_dict in [
    ("Base-0 Analytic (Def B, Trip-Level)", baselines_def_b["Base-0"]),
    ("Base-0 Analytic (Def A, Window-Only)", baselines_def_a["Base-0"]),
    ("Base-1 Ridge Window Regression", baselines_def_b["Base-1"]),
]:
    m = res_dict["metrics"]
    baseline_rows.append(
        {
            "Baseline": label,
            "Range MAE (km)": round(m["range_mae_km"], 4),
            "Range RMSE (km)": round(m["range_rmse_km"], 4),
            "SOC MAE (pp)": round(m["soc_mae_pp"], 4),
            "Power MAE (kW)": round(m["power_mae_kw"], 4),
            "Residual RMS": f"{m['residual_rms']:.2e}",
        }
    )
baseline_df = pd.DataFrame(baseline_rows)
print("\n=== Verified Baseline Performance on Test Set (n=36 trips) ===")
print(baseline_df.to_string(index=False))

# --- 4. 1x3 Bug-Fix Diagnostic Visualization ---
fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), constrained_layout=True)

# Panel A: Stratified allocation check across vehicles
vids_short = [v.replace("_60ah", "").replace("_ev_2016", "").replace("_ev_2023", "").replace("_75d_2016", "") for v in sorted(actual_alloc)]
x_v = np.arange(len(vids_short))
tr_v = [actual_alloc[v]["train"] for v in sorted(actual_alloc)]
va_v = [actual_alloc[v]["val"] for v in sorted(actual_alloc)]
te_v = [actual_alloc[v]["test"] for v in sorted(actual_alloc)]
axes[0].bar(x_v - 0.25, tr_v, width=0.25, color="#2563eb", label="Train (42)")
axes[0].bar(x_v, va_v, width=0.25, color="#f59e0b", label="Val (9)")
axes[0].bar(x_v + 0.25, te_v, width=0.25, color="#10b981", label="Test (9)")
axes[0].set_xticks(x_v)
axes[0].set_xticklabels(vids_short, rotation=15, ha="right")
axes[0].set_ylabel("Trips per Vehicle")
axes[0].set_title("Fix 1: Exact 70/15/15 Allocation (42 / 9 / 9)")
axes[0].legend(fontsize=8)

# Panel B: Definition B vs Definition A vs Base-1 Range MAE
names_b = ["Base-0\nDef B\n(Trip Physics)", "Base-0\nDef A\n(Window Physics)", "Base-1\nRidge\n(Linear ML)"]
vals_b = [
    max(baselines_def_b["Base-0"]["metrics"]["range_mae_km"], 1e-4),
    baselines_def_a["Base-0"]["metrics"]["range_mae_km"],
    baselines_def_b["Base-1"]["metrics"]["range_mae_km"],
]
bars_b = axes[1].bar(range(3), vals_b, color=["#059669", "#f59e0b", "#64748b"])
axes[1].set_yscale("log")
axes[1].set_xticks(range(3))
axes[1].set_xticklabels(names_b, fontsize=9)
for idx_b, bar in enumerate(bars_b):
    raw_v = baselines_def_b["Base-0"]["metrics"]["range_mae_km"] if idx_b == 0 else vals_b[idx_b]
    axes[1].text(bar.get_x() + bar.get_width() / 2.0, bar.get_height() * 1.25, f"{raw_v:.4f} km" if raw_v < 1 else f"{raw_v:.1f} km", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
axes[1].set_ylim(1e-4, max(vals_b) * 4.5)
axes[1].set_ylabel("Test Range MAE (km, log scale)")
axes[1].set_title("Fix 2: Analytic Def B vs Def A & Ridge")

# Panel C: Reconstructed 600 s Trip Trajectory: True vs Base-0 Def B vs Def A vs Ridge
test_win = prepared_e1.test_dataset.windows
trip_arr = np.asarray(test_win.trip_ids)
start_arr = np.asarray(test_win.start_idx)
# Pick an arterial or highway test trip with rich range variation
cand_trips = [t for t in sorted(set(trip_arr)) if "__arterial__" in t] or sorted(set(trip_arr))
demo_trip = cand_trips[0]
# Non-overlapping windows at start_idx = 0, 60, 120, ..., 540 cover 0..600 s cleanly (60 % stride == 0)
win_mask = (trip_arr == demo_trip) & ((start_arr % 60) == 0)
sel_idx = np.where(win_mask)[0]
sel_idx = sel_idx[np.argsort(start_arr[sel_idx])]

true_rng_km = test_win.range_b_m[sel_idx].reshape(-1) / 1000.0
defb_rng_km = baselines_def_b["Base-0"]["predictions"]["range_hat_m"][sel_idx].reshape(-1) / 1000.0
defa_rng_km = baselines_def_a["Base-0"]["predictions"]["range_hat_m"][sel_idx].reshape(-1) / 1000.0
ridge_rng_km = baselines_def_b["Base-1"]["predictions"]["range_hat_m"][sel_idx].reshape(-1) / 1000.0
t_axis = np.arange(len(true_rng_km))

axes[2].plot(t_axis, true_rng_km, color="#0f172a", lw=2.2, label="Ground Truth Range B")
axes[2].plot(t_axis, defb_rng_km, color="#10b981", ls="--", lw=1.6, label="Base-0 Def B (overlaps truth)")
axes[2].plot(t_axis, defa_rng_km, color="#f59e0b", lw=1.2, alpha=0.85, label="Base-0 Def A (window drift)")
axes[2].plot(t_axis, ridge_rng_km, color="#64748b", lw=1.1, alpha=0.85, label="Base-1 Ridge")
axes[2].set_xlabel("Time (s)")
axes[2].set_ylabel("Remaining Range (km)")
axes[2].set_title(f"Baseline Trajectory Check ({demo_trip})")
axes[2].legend(fontsize=7.5, loc="best")

fig.suptitle("Verification of Split Stratification & Baseline Physics APIs", fontsize=12.5, fontweight="bold")
fix_path = NOTEBOOK_PLOTS_DIR / "sec3_baseline_bugfixes.png"
fig.savefig(fix_path, bbox_inches="tight")
plt.show()
print(f"Saved baseline verification figure -> {fix_path}")
"""
        )
    )

    cells.append(
        code_cell(
            r"""# =============================================================================
# SECTION 3B: RUN AUTOMATED UNIT & INVARIANT TEST SUITE (pytest)
# =============================================================================
ensure_project_paths()
print(f"Running pytest with Python: {sys.executable}")
proc = subprocess.run(
    [sys.executable, "-m", "pytest", "tests", "-v"],
    cwd=str(REPO_ROOT),
    text=True,
    capture_output=True,
)
print(proc.stdout)
if proc.stderr.strip():
    print("STDERR:\n", proc.stderr)
if proc.returncode != 0:
    raise RuntimeError(f"pytest failed with exit code {proc.returncode}!")
print("All automated repository unit tests PASSED.")
"""
        )
    )

    # =========================================================================
    # SECTION 4: FULL-FLEDGED TRAINING (MODELS A, B, B+, C) + SPARSE/NOISY REGIME
    # =============================================================================
    cells.append(
        md_cell(
            r"""## Section 4: Full-Fledged Training (`Models A`, `B`, `B+`, `C`) & Challenging Sparse+Noisy Regime

### Controlled Neural Architecture & Physics Loss Equations
All models share an **identical causal backbone** (`LayerNorm -> 2-layer LSTM (hidden_dim=128) -> Residual MLP Fusion with Vehicle Statics -> 3 Output Heads`) with **verified parameter parity** (`verify_matched_architecture(Model A, Model B)`), so performance differences stem **solely from physics constraints**, not model size:

- **Dynamic Input Tensor `x_dyn`** `[B, T=60, 7]`: `[speed_mps, accel_mps2, grade_rad, elevation_m, distance_m, stop_flag, ambient_temp_c]`
- **Static Input Tensor `x_stat`** `[B, 9]`: `[mass_kg, Cd, frontal_area, C_rr, battery_capacity_J, eta_dt, eta_rg, P_aux_base_W, lambda_rot]`
- **Total Training Objective:**
  $$\mathcal{L}(\theta, t) = \underbrace{\mathcal{L}_0^{\text{SOC}} + \mathcal{L}_0^{P_{\text{batt}}} + \mathcal{L}_0^{R_B}}_{\mathcal{L}_{\text{data}}} + \lambda(t)\Big(\underbrace{\mathcal{L}_1}_{\text{Discrete Energy Conservation}} + \underbrace{\mathcal{L}_2}_{\text{SOC}\in[0,1]\text{ Bounds}} + \underbrace{\mathcal{L}_3}_{\text{SOC Monotonicity}}\Big) + c_r \underbrace{\mathcal{L}_4}_{\text{Range-Power Coupling}}$$
  where the **discrete battery energy conservation residual** is:
  $$r_t = \widehat{\text{SOC}}_{t+1} - \widehat{\text{SOC}}_t + \frac{\hat{P}_{\text{batt},t}\,\Delta t}{E_{\text{usable}}} \approx 0$$
  and $\lambda(t) = \lambda_{\max}\min\!\left(1, \frac{\text{epoch}}{t_{\text{warmup}}}\right)$ warms up linearly so kinematics/embeddings stabilize before enforcing differential conservation.

### Models Trained in This Section
1. **Standard Clean Regime (`100%` data, `soc_k=1`, no noise):**
   - **Model A**: Pure data-driven LSTM ($\lambda_{\max} = 0$).
   - **Model B**: Calibrated PINN ($\lambda_{\max} = 0.01$, optimal from E7 sweep).
   - **Model B+**: Extended PINN enabling $\mathcal{L}_4$ range-energy consistency (`use_range_consistency=True`, `c_r=0.2`, delayed best-checkpointing after warmup `min_ckpt_epoch=warmup_epochs`).
   - **Model C**: Temporal Self-Attention PINN (`use_attention=True`, causal lower-triangular mask).
2. **Challenging Sparse & Noisy Telemetry Regime (`25%` training trips, sparse SOC every `k=60 s`, realistic Gaussian sensor noise `True`):**
   - Directly compares **Model A vs Model B** when telemetry is degraded—the real-world setting where physics constraints act as a strong physical regularizer!

> **How to Explain This to Your Professor:**
> *"We enforce a strictly controlled experiment: Model A and Model B have the exact same number of weights, learning rate (`1e-3`), batch size (`256`), and early stopping (`patience=15`). Adding physics terms $\mathcal{L}_1$–$\mathcal{L}_3$ with a calibrated warmup ($\lambda_{\max}=0.01$) forces the network's SOC and Power heads to obey energy conservation, reducing physics residual violations and improving generalization under sparse or noisy telemetry."*"""
        )
    )

    cells.append(
        code_cell(
            r"""# =============================================================================
# SECTION 4A: FULL-FLEDGED TRAINING CONFIGURATION & MULTI-MODEL TRAINING LOOP
# =============================================================================
import time
import torch

df, splits, vehicles = ensure_dataset_loaded()

from src.data.dataset import prepare_datasets
from src.models.pinn import build_model, verify_matched_architecture
from src.training.trainer import Trainer, TrainerConfig

# -----------------------------------------------------------------------------
# Execution Profile Selector:
#   TRAIN_MODE = "auto"      -> "full" (100 epochs) on CUDA GPU, "fast_cpu" (5 epochs) on CPU
#   TRAIN_MODE = "full"      -> always run full 100 epochs / warmup 10 / patience 15 (from configs/training.yaml)
#   TRAIN_MODE = "fast_cpu"  -> fast 5-epoch CPU verification run
# -----------------------------------------------------------------------------
TRAIN_MODE = "auto"
FORCE_FULL_ON_CPU = False  # Set True if you explicitly want 100 epochs on CPU (slow)

with open(TRAIN_CFG_YAML, "r") as f:
    base_train_cfg = yaml.safe_load(f)

has_cuda = torch.cuda.is_available()
if TRAIN_MODE == "auto":
    resolved_mode = "full" if (has_cuda or FORCE_FULL_ON_CPU) else "fast_cpu"
else:
    resolved_mode = TRAIN_MODE

if resolved_mode == "full":
    if not has_cuda:
        warnings.warn(
            "Running FULL 100-epoch training on CPU (~20x slower than GPU). Enable Colab T4 GPU for fast runs!",
            RuntimeWarning,
        )
    RUN_EPOCHS = int(base_train_cfg.get("epochs", 100))
    RUN_WARMUP = int(base_train_cfg.get("warmup_epochs", 10))
    RUN_PATIENCE = int(base_train_cfg.get("patience", 15))
else:
    # Fast CPU verification profile: exercises full multi-model loop & warmup quickly without hanging
    RUN_EPOCHS = 5
    RUN_WARMUP = 2
    RUN_PATIENCE = 3

RUN_BATCH_SIZE = int(base_train_cfg.get("batch_size", 256))
RUN_LAMBDA_MAX = float(base_train_cfg.get("lambda_max", 0.01))
RUN_LR = float(base_train_cfg.get("learning_rate", 1e-3))
RUN_HIDDEN = int(base_train_cfg.get("hidden_dim", 128))
RUN_LAYERS = int(base_train_cfg.get("num_layers", 2))
RUN_DROPOUT = float(base_train_cfg.get("dropout", 0.1))
RUN_T_SEQ = int(base_train_cfg.get("T_seq", 60))
RUN_STRIDE = int(base_train_cfg.get("stride", 5))
ACTIVE_DEVICE = "cuda" if has_cuda else "cpu"

print(
    f"Training Profile : {resolved_mode.upper()} | device={ACTIVE_DEVICE} | "
    f"epochs={RUN_EPOCHS} | warmup={RUN_WARMUP} | patience={RUN_PATIENCE} | "
    f"batch_size={RUN_BATCH_SIZE} | lambda_max={RUN_LAMBDA_MAX}"
)

# Verify Model A and Model B have strictly matched architecture & parameter counts
_m_a = build_model("A", hidden_dim=RUN_HIDDEN, num_layers=RUN_LAYERS, dropout=RUN_DROPOUT)
_m_b = build_model("B", hidden_dim=RUN_HIDDEN, num_layers=RUN_LAYERS, dropout=RUN_DROPOUT)
_m_c = build_model("C", hidden_dim=RUN_HIDDEN, num_layers=RUN_LAYERS, dropout=RUN_DROPOUT)
verify_matched_architecture(_m_a, _m_b)
print(
    "Architecture Parity Check PASSED -> "
    f"Model A/B params: {sum(p.numel() for p in _m_a.parameters()):,} | "
    f"Model C (+Attention) params: {sum(p.numel() for p in _m_c.parameters()):,}"
)

# Reuse canonical clean dataset prepared in Section 3 (or build if skipped)
if "prepared_e1" not in globals() or prepared_e1 is None:
    prepared_e1 = prepare_datasets(
        df, splits, t_seq=RUN_T_SEQ, stride=RUN_STRIDE, ablation_fraction=1.0, soc_k=1, noise_enabled=False
    )

# 1. Standard Clean Regime Training: Models A, B, B+ (L4), and C (Attention)
main_specs = [
    ("A", dict(model_id="A", lambda_max=0.0, use_range_consistency=False, use_attention=False, min_ckpt_epoch=None)),
    ("B", dict(model_id="B", lambda_max=RUN_LAMBDA_MAX, use_range_consistency=False, use_attention=False, min_ckpt_epoch=None)),
    ("B+", dict(model_id="B", lambda_max=RUN_LAMBDA_MAX, use_range_consistency=True, c_r=0.2, use_attention=False, min_ckpt_epoch=min(RUN_WARMUP, max(1, RUN_EPOCHS // 2)))),
    ("C", dict(model_id="C", lambda_max=RUN_LAMBDA_MAX, use_range_consistency=False, use_attention=True, min_ckpt_epoch=None)),
]

results_main = {}
print("\n=== Training Standard Clean Models (A, B, B+, C) ===")
for tag, overrides in main_specs:
    cfg = TrainerConfig(
        T_seq=RUN_T_SEQ,
        stride=RUN_STRIDE,
        batch_size=RUN_BATCH_SIZE,
        hidden_dim=RUN_HIDDEN,
        num_layers=RUN_LAYERS,
        dropout=RUN_DROPOUT,
        learning_rate=RUN_LR,
        epochs=RUN_EPOCHS,
        warmup_epochs=RUN_WARMUP,
        patience=RUN_PATIENCE,
        seed=0,
        device=ACTIVE_DEVICE,
        **overrides,
    )
    run_name = f"nb_clean_{tag.replace('+', 'plus')}_seed0"
    res = Trainer(cfg, prepared_e1, root_dir=NOTEBOOK_RUN_ROOT).fit(run_id=run_name, save_artifacts=True)
    results_main[tag] = res
    tm = res.test_metrics
    print(
        f"  [{tag:2s}] best_ep={res.best_epoch:3d}/{res.epochs_run:3d} | "
        f"Range MAE={tm['range_mae_km']:6.2f} km | SOC MAE={tm['soc_mae_pp']:5.2f} pp | "
        f"Power MAE={tm['power_mae_kw']:5.2f} kW | Resid RMS={tm['residual_rms']:.5f} | "
        f"time={res.wall_clock_s:5.1f}s"
    )

# 2. Challenging Sparse + Noisy Regime: 25% trips, SOC only every 60 s, Sensor Noise ON
print("\n=== Training Challenging Sparse+Noisy Regime (25% Trips, k=60 s, Noise ON) ===")
prepared_hard = prepare_datasets(
    df,
    splits,
    t_seq=RUN_T_SEQ,
    stride=RUN_STRIDE,
    ablation_fraction=0.25,
    soc_k=60,
    noise_enabled=True,
    noise_seed=42,
    ablation_seed=0,
)
results_hard = {}
for tag, lam in [("A_hard", 0.0), ("B_hard", RUN_LAMBDA_MAX)]:
    mid = tag.split("_")[0]
    cfg_h = TrainerConfig(
        model_id=mid,
        T_seq=RUN_T_SEQ,
        stride=RUN_STRIDE,
        batch_size=RUN_BATCH_SIZE,
        hidden_dim=RUN_HIDDEN,
        num_layers=RUN_LAYERS,
        dropout=RUN_DROPOUT,
        use_attention=False,
        learning_rate=RUN_LR,
        epochs=RUN_EPOCHS,
        warmup_epochs=RUN_WARMUP,
        lambda_max=lam,
        patience=RUN_PATIENCE,
        seed=0,
        ablation_fraction=0.25,
        soc_k=60,
        noise_enabled=True,
        device=ACTIVE_DEVICE,
    )
    res_h = Trainer(cfg_h, prepared_hard, root_dir=NOTEBOOK_RUN_ROOT).fit(
        run_id=f"nb_{tag}_seed0", save_artifacts=True
    )
    results_hard[tag] = res_h
    tm = res_h.test_metrics
    print(
        f"  [{tag:6s}] best_ep={res_h.best_epoch:3d}/{res_h.epochs_run:3d} | "
        f"Range MAE={tm['range_mae_km']:6.2f} km | SOC MAE={tm['soc_mae_pp']:5.2f} pp | "
        f"Power MAE={tm['power_mae_kw']:5.2f} kW | Resid RMS={tm['residual_rms']:.5f}"
    )

# Build clean comparison summary DataFrame
summary_rows = []
for name, res in list(results_main.items()) + list(results_hard.items()):
    tm = res.test_metrics
    summary_rows.append(
        {
            "Run": name,
            "Best Ep": f"{res.best_epoch}/{res.epochs_run}",
            "Range MAE (km)": round(tm["range_mae_km"], 2),
            "Range RMSE (km)": round(tm["range_rmse_km"], 2),
            "SOC MAE (pp)": round(tm["soc_mae_pp"], 2),
            "Power MAE (kW)": round(tm["power_mae_kw"], 2),
            "Resid RMS": round(tm["residual_rms"], 5),
            "SOC Bound Viol (%)": round(tm["soc_bound_viol_pct"], 2),
            "SOC Mono Viol (%)": round(tm["soc_mono_viol_pct"], 2),
            "Time (s)": round(res.wall_clock_s, 1),
        }
    )
train_summary_df = pd.DataFrame(summary_rows)
print("\n=== Section 4 Live Training Summary Table ===")
print(train_summary_df.to_string(index=False))
"""
        )
    )

    cells.append(
        code_cell(
            r"""# =============================================================================
# SECTION 4B: 2x2 TRAINING DYNAMICS, LOSS DECOMPOSITION & CLEAN-VS-HARD PLOTS
# =============================================================================
if "results_main" not in globals() or not results_main:
    raise RuntimeError("Please run Section 4A first to populate results_main and results_hard.")

MODEL_STYLES = {
    "A": ("#dc2626", "-", "Model A (Pure-Data LSTM)"),
    "B": ("#2563eb", "-", "Model B (PINN L1-L3)"),
    "B+": ("#059669", "--", "Model B+ (PINN + L4 Range)"),
    "C": ("#7c3aed", "-.", "Model C (Attention + PINN)"),
}

fig, axes = plt.subplots(2, 2, figsize=(15, 10), constrained_layout=True)

# --- Panel 1 (Top-Left): Validation Data Loss Curves + Best Checkpoint Markers ---
ax = axes[0, 0]
for tag, (color, ls, label) in MODEL_STYLES.items():
    hist = results_main[tag].history
    ep = [h["epoch"] for h in hist]
    vloss = [h["val_loss_data"] for h in hist]
    best_ep = results_main[tag].best_epoch
    best_y = next((h["val_loss_data"] for h in hist if h["epoch"] == best_ep), vloss[-1])
    ax.plot(ep, vloss, color=color, ls=ls, lw=1.8, label=label)
    ax.scatter([best_ep], [best_y], color=color, edgecolor="white", s=55, zorder=5)
ax.set_yscale("log")
ax.set_xlabel("Epoch")
ax.set_ylabel("Validation Data Loss (log scale)")
ax.set_title("Validation Data Convergence Across Architectures (Dots = Best Ckpt)")
ax.legend(fontsize=8.5)

# --- Panel 2 (Top-Right): Validation Physics Residual RMS + Warmup Schedule ---
ax = axes[0, 1]
for tag, (color, ls, label) in MODEL_STYLES.items():
    hist = results_main[tag].history
    ep = [h["epoch"] for h in hist]
    res_rms = [h["val_residual_rms"] for h in hist]
    ax.plot(ep, res_rms, color=color, ls=ls, lw=1.8, label=tag)
ax.set_xlabel("Epoch")
ax.set_ylabel("Validation Conservation Residual RMS")
ax.set_title("Physics Conservation Violation (Lower = Tighter dSOC/dt Coupling)")
ax_lam = ax.twinx()
ax_lam.spines["top"].set_visible(False)
b_hist = results_main["B"].history
ax_lam.plot(
    [h["epoch"] for h in b_hist],
    [h["train_lambda_t"] for h in b_hist],
    color="#94a3b8",
    ls=":",
    lw=1.8,
    label="lambda(t) schedule",
)
ax_lam.set_ylabel("Warmup Weight lambda(t)", color="#64748b")
ax_lam.tick_params(axis="y", labelcolor="#64748b")
l1, lb1 = ax.get_legend_handles_labels()
l2, lb2 = ax_lam.get_legend_handles_labels()
ax.legend(l1 + l2, lb1 + lb2, loc="upper right", fontsize=8)

# --- Panel 3 (Bottom-Left): Individual Loss Components Inside Model B ---
ax = axes[1, 0]
b_ep = [h["epoch"] for h in b_hist]
comp_specs = [
    ("val_loss_soc", "#2563eb", "L0: SOC MSE"),
    ("val_loss_pow", "#ef4444", "L0: Power MSE"),
    ("val_loss_rng", "#10b981", "L0: Range MSE"),
    ("val_loss_consist", "#7c3aed", "L1: Conservation Residual"),
    ("val_loss_bounds", "#f59e0b", "L2+L3: Bounds & Monotonicity"),
]
for key, color, cname in comp_specs:
    vals = [max(h[key], 1e-9) for h in b_hist]
    ax.plot(b_ep, vals, color=color, lw=1.7, label=cname)
ax.set_yscale("log")
ax.set_xlabel("Epoch")
ax.set_ylabel("Loss Component Magnitude (log scale)")
ax.set_title("Model B Loss Term Decomposition During Training")
ax.legend(fontsize=8.5, ncol=2)

# --- Panel 4 (Bottom-Right): Clean vs Challenging Sparse+Noisy Comparison ---
ax = axes[1, 1]
groups = ["Range MAE (km)", "SOC MAE (pp)", "Power MAE (kW)"]
clean_a = [
    results_main["A"].test_metrics["range_mae_km"],
    results_main["A"].test_metrics["soc_mae_pp"],
    results_main["A"].test_metrics["power_mae_kw"],
]
clean_b = [
    results_main["B"].test_metrics["range_mae_km"],
    results_main["B"].test_metrics["soc_mae_pp"],
    results_main["B"].test_metrics["power_mae_kw"],
]
hard_a = [
    results_hard["A_hard"].test_metrics["range_mae_km"],
    results_hard["A_hard"].test_metrics["soc_mae_pp"],
    results_hard["A_hard"].test_metrics["power_mae_kw"],
]
hard_b = [
    results_hard["B_hard"].test_metrics["range_mae_km"],
    results_hard["B_hard"].test_metrics["soc_mae_pp"],
    results_hard["B_hard"].test_metrics["power_mae_kw"],
]

xg = np.arange(len(groups))
bw = 0.19
b_ca = ax.bar(xg - 1.5 * bw, clean_a, width=bw, color="#fca5a5", edgecolor="#b91c1c", label="A (Clean 100%)")
b_cb = ax.bar(xg - 0.5 * bw, clean_b, width=bw, color="#93c5fd", edgecolor="#1d4ed8", label="B (Clean 100%)")
b_ha = ax.bar(xg + 0.5 * bw, hard_a, width=bw, color="#dc2626", label="A (25%, k=60s, Noisy)")
b_hb = ax.bar(xg + 1.5 * bw, hard_b, width=bw, color="#1d4ed8", label="B (25%, k=60s, Noisy)")
for bars in (b_ca, b_cb, b_ha, b_hb):
    for bar in bars:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2.0, h + 1.0, f"{h:.1f}", ha="center", va="bottom", fontsize=7.5)
ax.set_xticks(xg)
ax.set_xticklabels(groups)
ax.set_ylabel("Test Error Magnitude (lower is better)")
ax.set_title("Clean (100%) vs Sparse+Noisy Regime: Model A vs Model B")
ax.legend(fontsize=8)

fig.suptitle("Training Convergence, Physics Residuals & Degraded-Telemetry Robustness", fontsize=13, fontweight="bold")
tr_plot_path = NOTEBOOK_PLOTS_DIR / "sec4_training_dynamics.png"
fig.savefig(tr_plot_path, bbox_inches="tight")
plt.show()
print(f"Saved training dynamics figure -> {tr_plot_path}")
"""
        )
    )

    # =========================================================================
    # SECTION 5: DEEP PHYSICAL TRAJECTORY, PARITY, SOC-BAND & ATTENTION ANALYSIS
    # =========================================================================
    cells.append(
        md_cell(
            r"""## Section 5: Physical Trajectory Rollouts, Parity Calibration, SOC-Band Errors & Attention Map

### Why Scalar Test MAE Is Never Enough
Two models with identical Range MAE can behave completely differently inside a real vehicle BMS:
1. **Continuous Trajectory Rollout:** Plotting $\widehat{\text{SOC}}(t)$, $\hat{P}_{\text{batt}}(t)$, $\widehat{\text{Range}}_B(t)$, and instantaneous energy-conservation residual $r_t$ over an entire **600 s held-out trip** exposes unphysical SOC jumps during stops or regenerative braking spikes.
2. **Parity Calibration ($y_{\text{pred}}$ vs. $y_{\text{true}}$):** Checks for systematic bias across short-range (city) vs. long-range (high-SOC highway) predictions.
3. **SOC-Quartile Stratification (`100-75%`, `75-50%`, `50-25%`, `25-0%`):** Range anxiety is sharpest below 25% SOC—measuring stratified MAE isolates low-SOC reliability.
4. **Causal Temporal Self-Attention (Model C):** Visualizing the $60 \times 60$ attention weights $A_{i,j}$ proves causality (strictly lower-triangular: $A_{i,j} = 0$ for future steps $j > i$) and shows which past driving events (acceleration surges, hills, regen braking) the PINN attends to when predicting current power and remaining range.

> **How to Explain This to Your Professor:**
> *"Beyond single-number test MAEs, we inspect a continuous 10-minute held-out trip across all three outputs plus the physics residual $r_t$, check parity calibration across all four EVs, stratify range errors by SOC quartile, and inspect Model C's causal attention heatmap to confirm zero future look-ahead."*"""
        )
    )

    cells.append(
        code_cell(
            r"""# =============================================================================
# SECTION 5A: MEMORY-SAFE BATCHED INFERENCE HELPER (SUPPORTS FALLBACK CHECKPOINTS)
# =============================================================================
df, splits, vehicles = ensure_dataset_loaded()

from src.data.dataset import EVSequenceDataset, prepare_datasets
from src.evaluation.evaluate import load_trained_checkpoint
from src.evaluation.metrics import compute_all_metrics, compute_soc_stratified_range_metrics
from src.losses.physics_loss import consistency_residual

if "prepared_e1" not in globals() or prepared_e1 is None:
    prepared_e1 = prepare_datasets(
        df, splits, t_seq=60, stride=5, ablation_fraction=1.0, soc_k=1, noise_enabled=False
    )

@torch.no_grad()
def predict_windows_batched(model, windows, batch_size: int = 256, device: str = "cpu") -> dict:
    '''Run memory-safe batched forward passes over SequenceWindows, preserving attention weights if present.'''
    model.eval()
    dev = torch.device(device)
    model = model.to(dev)
    ds = EVSequenceDataset(windows)
    loader = torch.utils.data.DataLoader(ds, batch_size=batch_size, shuffle=False)

    soc_list, pow_list, rng_list, attn_list = [], [], [], []
    for batch in loader:
        out = model(batch["x_dyn"].to(dev), batch["x_stat"].to(dev))
        soc_list.append(out["soc_hat"].cpu().numpy())
        pow_list.append(out["p_hat_w"].cpu().numpy())
        rng_list.append(out["range_hat_m"].cpu().numpy())
        if "attn_weights" in out:
            attn_list.append(out["attn_weights"].cpu().numpy())

    res = {
        "soc_hat": np.concatenate(soc_list, axis=0),
        "p_hat_w": np.concatenate(pow_list, axis=0),
        "range_hat_m": np.concatenate(rng_list, axis=0),
    }
    if attn_list:
        res["attn_weights"] = np.concatenate(attn_list, axis=0)
    return res

infer_device = "cuda" if torch.cuda.is_available() else "cpu"
test_win = prepared_e1.test_dataset.windows

# Gather models from Section 4 if present, else safely load committed E1 checkpoints
eval_models = {}
if "results_main" in globals() and results_main:
    for tag, res in results_main.items():
        if res.checkpoint_path is not None and res.scaler_path is not None:
            m, _, _ = load_trained_checkpoint(res.checkpoint_path, res.scaler_path, device=infer_device)
            eval_models[tag] = m
else:
    print("Section 4 results not in memory; falling back cleanly to committed E1 checkpoints...")
    for tag, run_id in [("A", "E1_model_A_seed0"), ("B", "E1_model_B_seed0")]:
        ckpt = REPO_ROOT / "models" / "checkpoints" / f"{run_id}.pt"
        scl = REPO_ROOT / "models" / "scalers" / f"{run_id}_scalers.pkl"
        if ckpt.is_file() and scl.is_file():
            m, _, _ = load_trained_checkpoint(ckpt, scl, device=infer_device)
            eval_models[tag] = m

if not eval_models:
    raise RuntimeError("No trained models or checkpoints available. Please run Section 4A first.")

eval_preds = {}
eval_stratified = {}
for tag, mdl in eval_models.items():
    p = predict_windows_batched(mdl, test_win, batch_size=256, device=infer_device)
    eval_preds[tag] = p
    eval_stratified[tag] = compute_soc_stratified_range_metrics(
        soc_true=test_win.soc,
        range_hat_m=p["range_hat_m"],
        range_true_m=test_win.range_b_m,
        range_mask=test_win.range_mask,
    )
    m_all = compute_all_metrics(
        soc_hat=p["soc_hat"],
        p_hat_w=p["p_hat_w"],
        range_hat_m=p["range_hat_m"],
        soc_true=test_win.soc,
        p_true_w=test_win.p_batt_w,
        range_true_m=test_win.range_b_m,
        range_mask=test_win.range_mask,
        dt_s=test_win.dt_s,
        e_usable_j=test_win.e_usable_j,
    )
    print(f"Evaluated [{tag:2s}] -> Range MAE={m_all['range_mae_km']:.2f} km | Resid RMS={m_all['residual_rms']:.5f}")
"""
        )
    )

    cells.append(
        code_cell(
            r"""# =============================================================================
# SECTION 5B: TRAJECTORY ROLLOUT, PARITY CALIBRATION, SOC QUARTILES & ATTENTION MAP
# =============================================================================
if "eval_preds" not in globals() or not eval_preds:
    raise RuntimeError("Please run Section 5A first.")

test_win = prepared_e1.test_dataset.windows
trip_arr = np.asarray(test_win.trip_ids)
start_arr = np.asarray(test_win.start_idx)

# Pick a continuous 600 s test trip by stitching non-overlapping windows (start_idx % 60 == 0)
preferred_trips = [t for t in sorted(set(trip_arr)) if "__highway__" in t] or sorted(set(trip_arr))
target_trip = preferred_trips[0]
stitch_mask = (trip_arr == target_trip) & ((start_arr % 60) == 0)
stitch_idx = np.where(stitch_mask)[0]
stitch_idx = stitch_idx[np.argsort(start_arr[stitch_idx])]

t_full = np.arange(len(stitch_idx) * test_win.soc.shape[1])
soc_true_pct = test_win.soc[stitch_idx].reshape(-1) * 100.0
pow_true_kw = test_win.p_batt_w[stitch_idx].reshape(-1) / 1000.0
rng_true_km = test_win.range_b_m[stitch_idx].reshape(-1) / 1000.0
e_usable_trip = float(test_win.e_usable_j[stitch_idx[0]])
dt_trip = float(test_win.dt_s[stitch_idx[0]])

PLOT_TAGS = [t for t in ("A", "B", "B+", "C") if t in eval_preds]
TAG_COLOR = {"A": "#dc2626", "B": "#2563eb", "B+": "#059669", "C": "#7c3aed"}

# -----------------------------------------------------------------------------
# Figure 5A: 4x1 Continuous 600 s Physical Trajectory Audit
# -----------------------------------------------------------------------------
fig_tr, axes_tr = plt.subplots(4, 1, figsize=(14, 11), sharex=True, constrained_layout=True)

axes_tr[0].plot(t_full, soc_true_pct, color="#0f172a", lw=2.2, label="True SOC")
axes_tr[1].plot(t_full, pow_true_kw, color="#0f172a", lw=1.8, alpha=0.85, label="True P_batt")
axes_tr[2].plot(t_full, rng_true_km, color="#0f172a", lw=2.2, label="True Range B")
axes_tr[3].axhline(0.0, color="#0f172a", ls="--", lw=1.0, label="Exact Conservation (r_t = 0)")

for tag in ("A", "B", "B+"):
    if tag not in eval_preds:
        continue
    p = eval_preds[tag]
    s_hat = p["soc_hat"][stitch_idx].reshape(-1)
    pw_hat = p["p_hat_w"][stitch_idx].reshape(-1)
    rg_hat = p["range_hat_m"][stitch_idx].reshape(-1)
    # Per-window conservation residual (excludes boundary discontinuities across 60 s chunks)
    r_win = consistency_residual(
        p["soc_hat"][stitch_idx],
        p["p_hat_w"][stitch_idx],
        dt_trip,
        e_usable_trip,
    )
    t_res = np.concatenate([np.arange(k * 60, k * 60 + 59) for k in range(len(stitch_idx))])

    c = TAG_COLOR[tag]
    axes_tr[0].plot(t_full, s_hat * 100.0, color=c, lw=1.4, alpha=0.9, label=f"Model {tag}")
    axes_tr[1].plot(t_full, pw_hat / 1000.0, color=c, lw=1.1, alpha=0.8, label=f"Model {tag}")
    axes_tr[2].plot(t_full, rg_hat / 1000.0, color=c, lw=1.5, alpha=0.9, label=f"Model {tag}")
    axes_tr[3].plot(t_res, r_win.reshape(-1), color=c, lw=1.0, alpha=0.8, label=f"Residual {tag} (RMS={np.sqrt(np.mean(r_win**2)):.4f})")

axes_tr[0].set_ylabel("SOC (%)")
axes_tr[0].set_title(f"Full 600 s Held-Out Test Trip Rollout ({target_trip})")
axes_tr[0].legend(loc="upper right", ncol=4, fontsize=8.5)
axes_tr[1].set_ylabel("Battery Power (kW)")
axes_tr[1].legend(loc="upper right", ncol=4, fontsize=8.5)
axes_tr[2].set_ylabel("Range B (km)")
axes_tr[2].legend(loc="upper right", ncol=4, fontsize=8.5)
axes_tr[3].set_ylabel("Physics Residual r_t")
axes_tr[3].set_xlabel("Time in Trip (s)")
axes_tr[3].legend(loc="upper right", ncol=4, fontsize=8.5)

traj_path = NOTEBOOK_PLOTS_DIR / "sec5a_test_trip_rollout.png"
fig_tr.savefig(traj_path, bbox_inches="tight")
plt.show()

# -----------------------------------------------------------------------------
# Figure 5B: 3x2 Parity Calibration (Predicted vs True) & Error Histograms
# -----------------------------------------------------------------------------
fig_par, axes_par = plt.subplots(3, 2, figsize=(13.5, 11.5), constrained_layout=True)

# Flatten valid mask for Range and sample up to 6,000 points for crisp scatter plotting
rng_eval = np.random.default_rng(0)
valid_flat = test_win.range_mask.reshape(-1) > 0.5
sub_all = rng_eval.choice(test_win.soc.size, size=min(6000, test_win.soc.size), replace=False)
valid_indices = np.where(valid_flat)[0]
sub_rng = rng_eval.choice(valid_indices, size=min(6000, len(valid_indices)), replace=False)

parity_specs = [
    ("Remaining Range B (km)", test_win.range_b_m.reshape(-1) / 1000.0, "range_hat_m", 1.0 / 1000.0, sub_rng),
    ("State of Charge SOC (%)", test_win.soc.reshape(-1) * 100.0, "soc_hat", 100.0, sub_all),
    ("Battery Power (kW)", test_win.p_batt_w.reshape(-1) / 1000.0, "p_hat_w", 1.0 / 1000.0, sub_all),
]

for row_i, (title_var, y_true_flat, pred_key, scale, idx_sub) in enumerate(parity_specs):
    ax_s = axes_par[row_i, 0]
    ax_h = axes_par[row_i, 1]
    yt_sub = y_true_flat[idx_sub]
    lo, hi = float(np.percentile(yt_sub, 1)), float(np.percentile(yt_sub, 99))
    ax_s.plot([lo, hi], [lo, hi], color="#0f172a", ls="--", lw=1.3, label="Ideal (y = x)")

    for tag in [t for t in ("A", "B") if t in eval_preds]:
        yp_full = eval_preds[tag][pred_key].reshape(-1) * scale
        yp_sub = yp_full[idx_sub]
        err = yp_full[valid_indices if row_i == 0 else slice(None)] - y_true_flat[valid_indices if row_i == 0 else slice(None)]
        mae_val = float(np.mean(np.abs(err)))
        ax_s.scatter(yt_sub, yp_sub, s=8, alpha=0.22, color=TAG_COLOR[tag], label=f"Model {tag} (MAE={mae_val:.2f})")
        # Clip extreme 0.5% histogram tails for readability
        q_lo, q_hi = np.percentile(err, [0.5, 99.5])
        ax_h.hist(err[(err >= q_lo) & (err <= q_hi)], bins=50, density=True, alpha=0.45, color=TAG_COLOR[tag], label=f"Model {tag} (std={np.std(err):.2f})")

    ax_h.axvline(0.0, color="#0f172a", ls="--", lw=1.1)
    ax_s.set_xlabel(f"True {title_var}")
    ax_s.set_ylabel(f"Predicted {title_var}")
    ax_s.set_title(f"{title_var} — Parity Scatter")
    ax_s.legend(fontsize=8)
    ax_h.set_xlabel("Prediction Error (Pred - True)")
    ax_h.set_ylabel("Density")
    ax_h.set_title(f"{title_var} — Error Distribution")
    ax_h.legend(fontsize=8)

fig_par.suptitle("Calibration & Error Distribution Across All Held-Out Test Windows", fontsize=13, fontweight="bold")
par_path = NOTEBOOK_PLOTS_DIR / "sec5b_parity_calibration.png"
fig_par.savefig(par_path, bbox_inches="tight")
plt.show()

# -----------------------------------------------------------------------------
# Figure 5C: SOC-Band Stratified Range MAE + Model C Causal Attention Heatmap
# -----------------------------------------------------------------------------
fig_diag, (ax_band, ax_attn) = plt.subplots(1, 2, figsize=(15, 5.2), constrained_layout=True)

soc_bands = ["75-100%", "50-75%", "25-50%", "0-25%"]
# Note: inspect actual keys returned by compute_soc_stratified_range_metrics dynamically
actual_band_keys = list(next(iter(eval_stratified.values())).keys())
xb = np.arange(len(actual_band_keys))
bw_s = 0.72 / max(len(PLOT_TAGS), 1)
for k_i, tag in enumerate(PLOT_TAGS):
    offset = (k_i - (len(PLOT_TAGS) - 1) / 2.0) * bw_s
    vals = [eval_stratified[tag][bk].get("range_mae_km", 0.0) for bk in actual_band_keys]
    bars = ax_band.bar(xb + offset, vals, width=bw_s, color=TAG_COLOR[tag], label=f"Model {tag}")
    for bar in bars:
        h = bar.get_height()
        if np.isfinite(h):
            ax_band.text(bar.get_x() + bar.get_width() / 2.0, h + 1.0, f"{h:.0f}", ha="center", va="bottom", fontsize=7.5)

ax_band.set_xticks(xb)
ax_band.set_xticklabels(actual_band_keys)
ax_band.set_xlabel("True SOC Operating Band")
ax_band.set_ylabel("Range MAE (km)")
ax_band.set_title("SOC-Stratified Range Error (High-SOC vs Critical Low-SOC)")
ax_band.legend(fontsize=8.5)

# Right panel: Model C causal temporal self-attention matrix (or conservation heatmap fallback)
if "C" in eval_preds and "attn_weights" in eval_preds["C"]:
    # Pick mid-trip window on the selected target trip
    attn_idx = stitch_idx[len(stitch_idx) // 2] if len(stitch_idx) > 0 else 0
    attn_mat = eval_preds["C"]["attn_weights"][attn_idx]
    im = ax_attn.imshow(attn_mat, cmap="viridis", aspect="auto", origin="upper")
    fig_diag.colorbar(im, ax=ax_attn, label="Attention Weight A[query_t, key_s]")
    ax_attn.set_xlabel("Key Timestep s (Past -> Current, 0..59 s)")
    ax_attn.set_ylabel("Query Timestep t (0..59 s)")
    ax_attn.set_title(f"Model C Causal Self-Attention ({target_trip}, t_start={start_arr[attn_idx]}s)\n(Upper Triangle == 0 Confirms Zero Future Leakage)")
else:
    # Graceful fallback if user skipped Section 4 and only E1 checkpoints (A & B) exist
    err_mat = np.abs(eval_preds["B"]["soc_hat"][stitch_idx[:6]] - test_win.soc[stitch_idx[:6]]) * 100.0
    im = ax_attn.imshow(err_mat, cmap="magma", aspect="auto")
    fig_diag.colorbar(im, ax=ax_attn, label="|SOC Error| (percentage points)")
    ax_attn.set_xlabel("Window Timestep (0..59 s)")
    ax_attn.set_ylabel("Consecutive 60 s Trip Chunk")
    ax_attn.set_title("Model B SOC Absolute Error Over Trip Chunks\n(Run Section 4A for Model C Attention Heatmap)")

fig_diag.suptitle("SOC-Band Reliability & Temporal Attention Interpretability", fontsize=12.5, fontweight="bold")
diag_path = NOTEBOOK_PLOTS_DIR / "sec5c_soc_bands_attention.png"
fig_diag.savefig(diag_path, bbox_inches="tight")
plt.show()
print(f"Saved Section 5 diagnostics -> {traj_path.name}, {par_path.name}, {diag_path.name}")
"""
        )
    )

    # =========================================================================
    # SECTION 6: FULL EXPERIMENT SUITE (E1-E9) & 9-EXPERIMENT DASHBOARD
    # =========================================================================
    cells.append(
        md_cell(
            r"""## Section 6: Full Benchmark Suite (`E1`–`E9`) Execution & Complete 9-Experiment Dashboard

### PRD §16 Benchmark Matrix
| ID | Config File | Purpose & Experimental Factor |
|---|---|---|
| **E1** | `e1_in_distribution.yaml` | Clean 100% baseline (`Base-0`, `Base-1`, `Model A`, `Model B` $\times 5$ seeds) |
| **E2** | `e2_data_ablation.yaml` | Data efficiency sweep (`5%, 10%, 25%, 50%, 100%` $\times$ `{A, B}` $\times 5$ seeds = 50 runs) |
| **E3** | `e3_sparse_soc.yaml` | Sparse SOC telemetry supervision ($k \in \{1, 10, 60, 300\}$ s $\times$ `{A, B}` $\times 5$ seeds) |
| **E4** | `e4_noise_robustness.yaml` | Sensor noise OFF vs ON across `{A, B}` $\times 5$ seeds |
| **E5** | `e5_leave_one_vehicle_out.yaml` | **4-Fold LOVO Cross-Vehicle Generalization** (hold out each entire EV $\times 5$ seeds = 40 runs) |
| **E6** | `e6_cross_regime.yaml` | Cross-Regime extrapolation: train `urban + arterial`, test `highway` |
| **E7** | `e7_lambda_sweep.yaml` | Physics regularization weight sweep $\lambda_{\max} \in \{10^{-3}, 10^{-2}, 10^{-1}, 1, 10\}$ on Validation MAE |
| **E8** | `e8_seq_length_sweep.yaml` | Window horizon sensitivity $T_{\text{seq}} \in \{30, 60, 120\}$ s |
| **E9** | `e9_param_sensitivity.yaml` | Analytic physics sensitivity to assumed `[C_rr, eta_dt]` (`low`, `mid`, `high`) |

### Smart Execution Controller
- By default, `EXPERIMENTS_TO_RUN = ["E9"]` runs **E9** live (< 1 second, deterministic) while reading the committed multi-seed `results/metrics/E1.json`–`E8.json` to render **all 9 plots and summary tables immediately**.
- On **Colab T4 GPU**, you can set `RUN_PRESET = "core"` (`E1, E2, E5, E7, E9`) or `RUN_PRESET = "all"` (`E1..E9`, full 196 runs) to re-train the entire benchmark from YAML configs—including **all 4 LOVO folds of E5** via `vehicles_subset`.

> **How to Explain This to Your Professor:**
> *"Experiments E1 through E9 test our PINN from every scientific angle: sample efficiency (E2), missing BMS SOC telemetry (E3), noisy sensors (E4), zero-shot unseen vehicle transfer (E5), unseen highway speed generalization (E6), physics weight selection without peeking at the test set (E7), memory horizon (E8), and sensitivity to assumed tire/drivetrain coefficients (E9)."*"""
        )
    )

    cells.append(
        code_cell(
            r"""# =============================================================================
# SECTION 6A: CONFIGURABLE EXPERIMENT RUNNER CONTROLLER (E1..E9 VIA YAML)
# =============================================================================
df, splits, vehicles = ensure_dataset_loaded()

from src.training.experiment_runner import load_experiment_config, run_experiment_suite

# Choose a preset:
#   "quick" -> ["E9"] (default: deterministic physics sensitivity in <1s + displays all existing E1..E9 results)
#   "core"  -> ["E1", "E2", "E5", "E7", "E9"] (GPU recommended: ~15-25 min)
#   "all"   -> ["E1", "E2", "E3", "E4", "E5", "E6", "E7", "E8", "E9"] (GPU only: ~45-70 min)
RUN_PRESET = "quick"
CUSTOM_EXPERIMENTS = None  # Or set e.g. ["E5", "E9"] to override RUN_PRESET

PRESET_MAP = {
    "quick": ["E9"],
    "core": ["E1", "E2", "E5", "E7", "E9"],
    "all": ["E1", "E2", "E3", "E4", "E5", "E6", "E7", "E8", "E9"],
}
EXPERIMENTS_TO_RUN = CUSTOM_EXPERIMENTS if CUSTOM_EXPERIMENTS is not None else PRESET_MAP[RUN_PRESET]

EXP_YAML_MAP = {
    "E1": "e1_in_distribution.yaml",
    "E2": "e2_data_ablation.yaml",
    "E3": "e3_sparse_soc.yaml",
    "E4": "e4_noise_robustness.yaml",
    "E5": "e5_leave_one_vehicle_out.yaml",
    "E6": "e6_cross_regime.yaml",
    "E7": "e7_lambda_sweep.yaml",
    "E8": "e8_seq_length_sweep.yaml",
    "E9": "e9_param_sensitivity.yaml",
}

if any(e != "E9" for e in EXPERIMENTS_TO_RUN) and not torch.cuda.is_available():
    warnings.warn(
        f"Running multi-seed suite {EXPERIMENTS_TO_RUN} on CPU will be slow! Switch Colab Runtime to T4 GPU.",
        RuntimeWarning,
    )

print(f"Executing experiments from configs/experiments/: {EXPERIMENTS_TO_RUN}")
for exp_id in EXPERIMENTS_TO_RUN:
    cfg_path = REPO_ROOT / "configs" / "experiments" / EXP_YAML_MAP[exp_id]
    exp_cfg = load_experiment_config(cfg_path)
    out = run_experiment_suite(
        experiment_id=exp_id,
        df=df,
        split_ids=splits,
        root_dir=REPO_ROOT,
        vehicles_yaml=VEHICLES_YAML,
        seeds=[int(s) for s in exp_cfg.get("seeds", [0, 1, 2, 3, 4])],
        epochs=int(exp_cfg.get("epochs", 100)),
        warmup_epochs=int(exp_cfg.get("warmup_epochs", 10)),
        hidden_dim=int(exp_cfg.get("hidden_dim", 128)),
        num_layers=int(exp_cfg.get("num_layers", 2)),
        dropout=float(exp_cfg.get("dropout", 0.1)),
        batch_size=int(exp_cfg.get("batch_size", 256)),
        learning_rate=float(exp_cfg.get("learning_rate", 1e-3)),
        t_seq=int(exp_cfg.get("T_seq", 60)),
        stride=int(exp_cfg.get("stride", 5)),
        lambda_max=float(exp_cfg.get("lambda_max", 1.0)),
        ablation_fractions=exp_cfg.get("ablation_fractions"),
        soc_k_intervals=exp_cfg.get("soc_k_intervals"),
        lambda_grid=exp_cfg.get("lambda_grid"),
        t_seq_grid=exp_cfg.get("t_seq_grid"),
        vehicles_subset=exp_cfg.get("vehicles"),  # Ensures all 4 LOVO folds run for E5
    )
    print(f"\nCompleted {exp_id}: wrote results/metrics/{exp_id}.json & results/tables/{exp_id}.md")
"""
        )
    )

    cells.append(
        code_cell(
            r"""# =============================================================================
# SECTION 6B: COMPLETE 3x3 VISUAL DASHBOARD FOR ALL 9 EXPERIMENTS (E1..E9)
# =============================================================================
ensure_project_paths()
METRICS_DIR = REPO_ROOT / "results" / "metrics"
TABLES_DIR = REPO_ROOT / "results" / "tables"

def _load_metric_json(exp_id: str) -> dict:
    path = METRICS_DIR / f"{exp_id}.json"
    if not path.is_file():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))

def _safe_stat(entry: dict, metric_key: str, default: float = 0.0) -> tuple:
    '''Safely extract (mean, std) across heterogeneous E1-E9 JSON schemas (E2 reduced keys / E5 std_across_folds).'''
    sub = entry.get(metric_key, {})
    if not isinstance(sub, dict):
        return (float(default), 0.0)
    mean_v = float(sub.get("mean", default))
    std_v = float(sub.get("std", sub.get("std_across_folds", 0.0)))
    return (mean_v, std_v)

e_data = {f"E{i}": _load_metric_json(f"E{i}") for i in range(1, 10)}

fig_dash, axes = plt.subplots(3, 3, figsize=(18, 14), constrained_layout=True)

# --- E1: In-Distribution Comparison ---
ax = axes[0, 0]
e1 = e_data["E1"].get("aggregated", {})
if e1:
    models_e1 = [m for m in ("Base-0", "Base-1", "A", "B") if m in e1]
    means = [_safe_stat(e1[m], "range_mae_km")[0] for m in models_e1]
    stds = [_safe_stat(e1[m], "range_mae_km")[1] for m in models_e1]
    cols = ["#10b981", "#64748b", "#dc2626", "#2563eb"][:len(models_e1)]
    bars = ax.bar(range(len(models_e1)), means, yerr=stds, capsize=4, color=cols)
    ax.set_xticks(range(len(models_e1)))
    ax.set_xticklabels(models_e1)
    for bar, m_val in zip(bars, means):
        ax.text(bar.get_x() + bar.get_width() / 2.0, m_val + 4, f"{m_val:.1f}", ha="center", va="bottom", fontsize=8)
    ax.set_ylabel("Test Range MAE (km)")
    ax.set_title("E1: In-Distribution Model Comparison")

# --- E2: Data-Efficiency Ablation (5%..100%) ---
ax = axes[0, 1]
e2 = e_data["E2"].get("aggregated", {})
if e2:
    fracs = e_data["E2"].get("fractions", [0.05, 0.1, 0.25, 0.5, 1.0])
    pct_labels = [f"{int(round(f*100))}%" for f in fracs]
    for mid, col, mk in [("A", "#dc2626", "o"), ("B", "#2563eb", "s")]:
        m_vals, s_vals = [], []
        for pl in pct_labels:
            ent = e2.get(f"{mid} ({pl})", {})
            mv, sv = _safe_stat(ent, "range_mae_km")
            m_vals.append(mv)
            s_vals.append(sv)
        ax.errorbar(range(len(fracs)), m_vals, yerr=s_vals, marker=mk, capsize=3, lw=1.8, color=col, label=f"Model {mid}")
    ax.set_xticks(range(len(fracs)))
    ax.set_xticklabels(pct_labels)
    ax.set_xlabel("Training Trip Fraction")
    ax.set_ylabel("Test Range MAE (km)")
    ax.set_title("E2: Data-Efficiency Ablation")
    ax.legend(fontsize=8.5)

# --- E3: Sparse SOC Supervision (k=1..300 s) ---
ax = axes[0, 2]
e3 = e_data["E3"].get("aggregated", {})
if e3:
    ks = [1, 10, 60, 300]
    xk = np.arange(len(ks))
    for mid, col, mk in [("A", "#dc2626", "o"), ("B", "#2563eb", "s")]:
        m_vals = [_safe_stat(e3.get(f"{mid} (k={k})", {}), "soc_mae_pp")[0] for k in ks]
        s_vals = [_safe_stat(e3.get(f"{mid} (k={k})", {}), "soc_mae_pp")[1] for k in ks]
        ax.errorbar(xk, m_vals, yerr=s_vals, marker=mk, capsize=3, lw=1.8, color=col, label=f"Model {mid}")
    ax.set_xticks(xk)
    ax.set_xticklabels([f"k={k}s" for k in ks])
    ax.set_xlabel("SOC Label Interval")
    ax.set_ylabel("SOC MAE (percentage points)")
    ax.set_title("E3: Sparse SOC Supervision")
    ax.legend(fontsize=8.5)

# --- E4: Sensor Noise Robustness (Clean vs Noisy) ---
ax = axes[1, 0]
e4 = e_data["E4"].get("aggregated", {})
if e4:
    conds = ["clean", "noisy"]
    xc = np.arange(len(conds))
    w4 = 0.34
    for offset, mid, col in [(-w4 / 2, "A", "#dc2626"), (w4 / 2, "B", "#2563eb")]:
        m_vals = [_safe_stat(e4.get(f"{mid} ({c})", {}), "power_mae_kw")[0] for c in conds]
        s_vals = [_safe_stat(e4.get(f"{mid} ({c})", {}), "power_mae_kw")[1] for c in conds]
        bars = ax.bar(xc + offset, m_vals, yerr=s_vals, width=w4, capsize=3, color=col, label=f"Model {mid}")
        for bar, mv in zip(bars, m_vals):
            ax.text(bar.get_x() + bar.get_width() / 2.0, mv + 0.08, f"{mv:.2f}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(xc)
    ax.set_xticklabels(["Clean Telemetry", "Gaussian Noise ON"])
    ax.set_ylabel("Power MAE (kW)")
    ax.set_title("E4: Sensor Noise Robustness")
    ax.legend(fontsize=8.5)

# --- E5: Leave-One-Vehicle-Out (4 Folds + Macro Avg) ---
ax = axes[1, 1]
e5_a = e_data["E5"].get("model_A", {}).get("per_fold", {})
e5_b = e_data["E5"].get("model_B", {}).get("per_fold", {})
if e5_a and e5_b:
    folds = sorted(e5_a.keys())
    xf = np.arange(len(folds))
    w5 = 0.36
    ma = [_safe_stat(e5_a[f], "range_mae_km")[0] for f in folds]
    sa = [_safe_stat(e5_a[f], "range_mae_km")[1] for f in folds]
    mb = [_safe_stat(e5_b[f], "range_mae_km")[0] for f in folds]
    sb_v = [_safe_stat(e5_b[f], "range_mae_km")[1] for f in folds]
    ax.bar(xf - w5 / 2, ma, yerr=sa, width=w5, capsize=3, color="#dc2626", label="Model A")
    ax.bar(xf + w5 / 2, mb, yerr=sb_v, width=w5, capsize=3, color="#2563eb", label="Model B")
    short_f = [f.replace("_60ah", "").replace("_ev_2016", "").replace("_ev_2023", "").replace("_75d_2016", "") for f in folds]
    ax.set_xticks(xf)
    ax.set_xticklabels(short_f, rotation=15, ha="right", fontsize=8.5)
    ax.set_ylabel("Held-Out Range MAE (km)")
    ax.set_title("E5: Leave-One-Vehicle-Out Generalization")
    ax.legend(fontsize=8.5)

# --- E6: Cross-Regime (Urban + Arterial -> Highway) ---
ax = axes[1, 2]
e6 = e_data["E6"].get("aggregated", {})
if e6:
    keys6 = [k for k in ("Model A", "Model B") if k in e6]
    # Dual metric normalized display: Range MAE (km) and Residual RMS x1000
    m_rng = [_safe_stat(e6[k], "range_mae_km")[0] for k in keys6]
    s_rng = [_safe_stat(e6[k], "range_mae_km")[1] for k in keys6]
    m_pwr = [_safe_stat(e6[k], "power_mae_kw")[0] for k in keys6]
    bars = ax.bar(range(len(keys6)), m_rng, yerr=s_rng, capsize=4, width=0.48, color=["#dc2626", "#2563eb"])
    for bar, mv, pv in zip(bars, m_rng, m_pwr):
        ax.text(bar.get_x() + bar.get_width() / 2.0, mv + 3, f"{mv:.1f} km\n(P={pv:.2f} kW)", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(range(len(keys6)))
    ax.set_xticklabels(keys6)
    ax.set_ylim(0, max(m_rng) * 1.25)
    ax.set_ylabel("Highway Test Range MAE (km)")
    ax.set_title("E6: Cross-Regime (Urban+Arterial -> Highway)")

# --- E7: Lambda Sweep (Log-X Validation Range MAE) ---
ax = axes[2, 0]
e7 = e_data["E7"].get("aggregated_val", {})
if e7:
    lam_grid = [0.001, 0.01, 0.1, 1.0, 10.0]
    lam_lbls = ["0.001", "0.01", "0.1", "1", "10"]
    m7 = [_safe_stat(e7.get(f"B (lambda={lbl})", e7.get(f"B (lambda={float(lbl)})", {})), "range_mae_km")[0] for lbl in lam_lbls]
    s7 = [_safe_stat(e7.get(f"B (lambda={lbl})", e7.get(f"B (lambda={float(lbl)})", {})), "range_mae_km")[1] for lbl in lam_lbls]
    ax.errorbar(lam_grid, m7, yerr=s7, marker="o", capsize=4, lw=2.0, color="#2563eb", label="Val Range MAE")
    sel_lam = float(e_data["E7"].get("selected_lambda_max", 0.01))
    ax.axvline(sel_lam, color="#10b981", ls="--", lw=1.6, label=f"Selected Opt: lambda={sel_lam}")
    ax.set_xscale("log")
    ax.set_xlabel("lambda_max (log scale)")
    ax.set_ylabel("Validation Range MAE (km)")
    ax.set_title("E7: Physics Loss Weight Selection Curve")
    ax.legend(fontsize=8)

# --- E8: Sequence Length Sweep (T_seq in {30, 60, 120}) ---
ax = axes[2, 1]
e8 = e_data["E8"].get("aggregated", {})
if e8:
    t_seqs = [30, 60, 120]
    m8_rng = [_safe_stat(e8.get(f"B (T_seq={t})", {}), "range_mae_km")[0] for t in t_seqs]
    s8_rng = [_safe_stat(e8.get(f"B (T_seq={t})", {}), "range_mae_km")[1] for t in t_seqs]
    m8_pwr = [_safe_stat(e8.get(f"B (T_seq={t})", {}), "power_mae_kw")[0] for t in t_seqs]
    xt = np.arange(len(t_seqs))
    bars = ax.bar(xt, m8_rng, yerr=s8_rng, capsize=4, width=0.45, color=["#60a5fa", "#2563eb", "#1e3a8a"])
    for bar, mv, pv in zip(bars, m8_rng, m8_pwr):
        ax.text(bar.get_x() + bar.get_width() / 2.0, mv + 3, f"{mv:.1f} km\n(P={pv:.2f} kW)", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(xt)
    ax.set_xticklabels([f"T_seq={t}s" for t in t_seqs])
    ax.set_ylim(0, max(m8_rng) * 1.25)
    ax.set_ylabel("Test Range MAE (km)")
    ax.set_title("E8: Sequence Horizon Sweep (Model B)")

# --- E9: Physical Parameter Sensitivity (C_rr, eta_dt) ---
ax = axes[2, 2]
e9 = e_data["E9"].get("sensitivity", {})
if e9:
    tiers = [t for t in ("low", "mid", "high") if t in e9]
    x9 = np.arange(len(tiers))
    rng9 = [float(e9[t]["mean_range_b_km"]) for t in tiers]
    pwr9 = [float(e9[t]["mean_p_batt_kw"]) for t in tiers]
    bars = ax.bar(x9, rng9, width=0.48, color=["#10b981", "#f59e0b", "#ef4444"], label="Mean Range B (km)")
    for bar, rv, pv in zip(bars, rng9, pwr9):
        ax.text(bar.get_x() + bar.get_width() / 2.0, rv + 4, f"{rv:.1f} km\n({pv:.2f} kW)", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x9)
    ax.set_xticklabels([f"{t.upper()}\n(Crr={e9[t]['c_rr']}, eta={e9[t]['eta_dt']})" for t in tiers], fontsize=8.5)
    ax.set_ylim(0, max(rng9) * 1.25)
    ax.set_ylabel("Analytic Mean Range B (km)")
    ax.set_title("E9: Assumed Parameter Sensitivity Bounds")

fig_dash.suptitle("Complete Experimental Benchmark Dashboard (Experiments E1–E9)", fontsize=14, fontweight="bold")
dash_path = NOTEBOOK_PLOTS_DIR / "sec6_all_9_experiments_dashboard.png"
fig_dash.savefig(dash_path, bbox_inches="tight")
plt.show()
print(f"Saved 9-experiment dashboard -> {dash_path}\n")

# Print authoritative markdown tables generated for E1..E9
print("=== Summary Tables Across E1–E9 (results/tables/E*.md) ===")
for i in range(1, 10):
    t_path = TABLES_DIR / f"E{i}.md"
    if t_path.is_file():
        print("-" * 72)
        print(t_path.read_text(encoding="utf-8").strip())
"""
        )
    )

    # =========================================================================
    # SECTION 7: REPORT GENERATION & COLAB ARTIFACT EXPORT
    # =========================================================================
    cells.append(
        md_cell(
            r"""## Section 7: HTML/PDF Report Regeneration & Artifact Bundle Download

This final section:
1. Executes `scripts/generate_final_report_pdf.py` to build the self-contained project report at `docs/EV_Range_Project_Report.html` (and compiles `docs/EV_Range_Project_Report.pdf` automatically when Google Chrome/Chromium is available; skips PDF gracefully without failing when running headless in Colab without Chrome).
2. Packages `results/` (metrics, tables, all notebook & benchmark plots) and `docs/EV_Range_Project_Report.*` into `ev_range_artifacts.zip` and triggers a browser download automatically when running inside Google Colab."""
        )
    )

    cells.append(
        code_cell(
            r"""# =============================================================================
# SECTION 7: REGENERATE FINAL REPORT & PACKAGE COLAB ARTIFACTS FOR DOWNLOAD
# =============================================================================
import zipfile

ensure_project_paths()
report_script = REPO_ROOT / "scripts" / "generate_final_report_pdf.py"
if report_script.is_file():
    rep_proc = subprocess.run(
        [sys.executable, str(report_script)],
        cwd=str(REPO_ROOT),
        text=True,
        capture_output=True,
    )
    print(rep_proc.stdout.strip())
    if rep_proc.stderr.strip():
        print("Report stderr:", rep_proc.stderr.strip())
    if rep_proc.returncode != 0:
        warnings.warn(f"Report generator returned code {rep_proc.returncode}")
else:
    print(f"Report generator not found at {report_script}")

# Collect generated plots & report artifacts into a portable zip archive
bundle_path = NOTEBOOK_RUN_ROOT / "ev_range_artifacts.zip"
files_to_zip = []
for folder in (NOTEBOOK_PLOTS_DIR, REPO_ROOT / "results" / "metrics", REPO_ROOT / "results" / "tables", REPO_ROOT / "results" / "plots"):
    if folder.is_dir():
        for p in sorted(folder.rglob("*")):
            if p.is_file() and p.name != ".gitkeep":
                files_to_zip.append(p)
for doc_name in ("EV_Range_Project_Report.html", "EV_Range_Project_Report.pdf"):
    doc_p = REPO_ROOT / "docs" / doc_name
    if doc_p.is_file():
        files_to_zip.append(doc_p)

with zipfile.ZipFile(bundle_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
    seen = set()
    for fp in files_to_zip:
        try:
            rel = str(fp.relative_to(REPO_ROOT))
        except ValueError:
            # Handle custom EV_NOTEBOOK_RUN_ROOT outside the repo tree cleanly
            rel = str(Path("notebook_runs") / fp.relative_to(NOTEBOOK_RUN_ROOT))
        if rel not in seen:
            zf.write(fp, arcname=rel)
            seen.add(rel)

print(f"\nPackaged {len(seen)} artifacts -> {bundle_path} ({bundle_path.stat().st_size / 1024:.1f} KB)")

# Trigger download automatically ONLY in active Google Colab runtime
if "google.colab" in sys.modules:
    from google.colab import files  # type: ignore[import-not-found]
    files.download(str(bundle_path))
    print("Colab browser download triggered!")
else:
    print("Local execution detected — all plots & zip bundle are saved under:", NOTEBOOK_RUN_ROOT)
"""
        )
    )

    return {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "colab": {
                "name": "EV_Range_Colab_Verification.ipynb",
                "provenance": [],
                "gpuType": "T4",
            },
            "kernelspec": {
                "display_name": "Python 3",
                "name": "python3",
            },
            "language_info": {
                "name": "python",
            },
            "accelerator": "GPU",
        },
        "cells": cells,
    }


def main() -> None:
    nb = build_notebook()
    serialized = json.dumps(nb, indent=2, ensure_ascii=False) + "\n"
    for target in TARGETS:
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(serialized, encoding="utf-8")
        print(f"Wrote {target} ({len(nb['cells'])} cells)")


if __name__ == "__main__":
    main()
