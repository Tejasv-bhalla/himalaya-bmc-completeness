import numpy as np
import pandas as pd
import pytest

from topic12.bmc import dist_km, kth_nearest, make_grid


def test_haversine_one_degree_latitude():
    # 1 deg of latitude on a 6378.137 km sphere = 111.32 km
    assert dist_km(78.0, 30.0, [78.0], [31.0], "haversine")[0] == pytest.approx(111.32, abs=0.01)


def test_fast_close_to_haversine_regionally():
    lons, lats = np.array([79.0, 80.5]), np.array([30.5, 29.0])
    f = dist_km(78.0, 30.0, lons, lats, "fast")
    h = dist_km(78.0, 30.0, lons, lats, "haversine")
    assert np.all(np.abs(f - h) / h < 0.01)


def test_kth_nearest_example_from_explanation():
    grid = pd.DataFrame({"lon": [0.0], "lat": [0.0]})
    # stations due north at 35, 60, 90, 140, 210 km (fast metric: 1 deg lat = 111.317 km)
    km = np.array([35, 60, 90, 140, 210.0])
    st = pd.DataFrame({"lon": 0.0, "lat": km / 111.3172})
    assert kth_nearest(grid, st, 4, "fast")[0] == pytest.approx(140, abs=0.1)
    assert np.isnan(kth_nearest(grid, st.iloc[:3], 4, "fast")[0])


def test_grid_lon_varies_fastest_like_expand_grid():
    g = make_grid([72, 72.2, 26, 26.1], 0.1)
    assert len(g) == 6
    assert np.allclose(g["lon"][:3], [72, 72.1, 72.2]) and np.allclose(g["lat"][:3], 26)
