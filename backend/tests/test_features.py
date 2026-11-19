import numpy as np
import pytest
from app.schemas import RoutePoint
from app.features import (
    haversine_distance,
    resample_route_to_1hz,
    build_16_features,
    create_sliding_windows
)

def test_haversine_distance():
    # Known distance: approx 111 km per latitude degree
    dist = haversine_distance(0.0, 0.0, 1.0, 0.0)
    assert 110_000 < dist < 112_000

def test_resample_route_to_1hz():
    # Create sample route with 3 points
    points = [
        RoutePoint(lat=9.88, lon=78.14),
        RoutePoint(lat=9.89, lon=78.14),
        RoutePoint(lat=9.90, lon=78.14)
    ]
    time_s, speed_kmh, cum_dist_m, coords = resample_route_to_1hz(points)

    assert len(time_s) >= 2
    assert time_s[1] - time_s[0] == 1.0 # 1 Hz grid
    assert len(speed_kmh) == len(time_s)
    assert len(cum_dist_m) == len(time_s)
    assert len(coords) == len(time_s)
    assert cum_dist_m[-1] > cum_dist_m[0]

def test_build_16_features_shape_and_order():
    N = 25
    time_s = np.arange(N, dtype=float)
    speed_kmh = np.linspace(10.0, 50.0, N)
    elevations = np.linspace(100.0, 120.0, N)
    cum_dist_m = np.linspace(0.0, 500.0, N)
    temp = 25.0

    X_16, accel, grade = build_16_features(time_s, speed_kmh, elevations, temp, cum_dist_m)

    # Validate shape
    assert X_16.shape == (N, 16)
    assert len(accel) == N
    assert len(grade) == N

    # Validate feature bounds & values
    # Feature 0: velocity km/h
    assert np.allclose(X_16[:, 0], speed_kmh)
    # Feature 3: ambient temp
    assert np.all(X_16[:, 3] == temp)
    # Feature 5: rolling resistance force
    assert np.allclose(X_16[:, 5], 129.492)
    # Features 7, 8, 9, 13, 14: training-consistent 0.0
    assert np.all(X_16[:, 7] == 0.0)
    assert np.all(X_16[:, 8] == 0.0)
    assert np.all(X_16[:, 9] == 0.0)
    assert np.all(X_16[:, 13] == 0.0)
    assert np.all(X_16[:, 14] == 0.0)
    # Feature 10: trip distance norm [0, 1]
    assert 0.0 <= X_16[0, 10] <= X_16[-1, 10] <= 1.0
    # No NaNs or infs
    assert not np.isnan(X_16).any()
    assert not np.isinf(X_16).any()

def test_sliding_window_construction():
    N = 30
    X = np.random.randn(N, 16).astype(np.float32)
    windows = create_sliding_windows(X, window_size=15)

    assert windows.shape == (N, 15, 16)
    # At step 14, window should equal X[0:15]
    assert np.allclose(windows[14], X[0:15])
    # At step 29, window should equal X[15:30]
    assert np.allclose(windows[29], X[15:30])
