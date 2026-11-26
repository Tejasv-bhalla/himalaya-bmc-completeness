"""Region geometry: projection, signed distance to a line, band polygon (synthetic geometry only)."""

import numpy as np
import pytest
from shapely.geometry import LineString

from topic12.bmc import dist_km
from topic12.paths import RAW
from topic12.region import arc_polygon, in_study_region, inside, project, signed_distance, unproject


def test_projection_round_trip_and_distance():
    lon, lat = np.array([72.0, 85.0, 96.0]), np.array([34.0, 29.0, 27.0])
    lo, la = unproject(*project(lon, lat))
    assert np.allclose(lo, lon) and np.allclose(la, lat)
    # distances from the projection centre are exact (great circle, R = 6371 km)
    x, y = project(np.array([80.0]), np.array([33.0]))
    assert np.hypot(x, y)[0] == pytest.approx(dist_km(85.0, 29.0, np.array([80.0]), np.array([33.0]),
                                                       "haversine")[0], rel=2e-3)


def test_signed_distance_north_positive():
    # short west-to-east segment on 29 N, so the chord coincides with the parallel
    x0, y0 = project(np.array([84.9, 85.1]), np.array([29.0, 29.0]))
    line = LineString(np.column_stack([x0, y0]))
    d = signed_distance(np.array([85.0, 85.0]), np.array([30.0, 28.0]), line)
    assert d[0] > 100 and d[1] < -100
    assert abs(d[0]) == pytest.approx(111, rel=0.02)


def test_band_polygon_contains_expected_points():
    x0, y0 = project(np.array([80.0, 90.0]), np.array([29.0, 29.0]))
    line = LineString(np.column_stack([x0, y0]))
    poly = arc_polygon(50, 250, line)
    ok = inside(np.array([85.0, 85.0, 85.0, 85.0]), np.array([29.0, 31.0, 28.0, 27.0]), poly)
    assert list(ok) == [True, True, False, False]  # 0, about +200, about -110, about -220 km


def test_magnitude_priority_ml_then_md_then_published():
    import pandas as pd
    from topic12.analysis_catalog import harmonise
    j = pd.DataFrame({"magnitude": [4.9, 3.4, 3.0, 4.8], "mag_type": ["mb", "Mc", "Mw", "mb"],
                      "ndi_ML": [4.1, 2.8, None, None], "ndi_MD": [4.1, 3.4, None, 3.2],
                      "ndi_MW": [None, None, 3.0, None]})
    h = harmonise(j)
    assert list(h["mag_analysis"]) == [4.1, 2.8, 3.0, 3.2]
    assert list(h["mag_analysis_source"]) == ["NDI ML", "NDI ML", "published Mw", "NDI MD"]


@pytest.mark.skipif(not (RAW / "himatibetmap" / "repo").exists(),
                    reason="needs the HimaTibetMap fault database: run `make fetch-himatibetmap`")
def test_study_region_excludes_points_beyond_front_ends():
    # real front (HimaTibetMap): Delhi-north is inside the band interior; a point east of the
    # eastern end (96.5E) projects onto the end point and is excluded
    ok = in_study_region(np.array([78.0, 96.5]), np.array([30.5, 28.6]))
    assert list(ok) == [True, False]


def test_drop_duplicates_keeps_row_closest_to_isc_origin():
    import pandas as pd
    from topic12.analysis_catalog import drop_duplicates
    t = pd.to_datetime(["2015-04-26 04:58:41", "2015-04-26 04:58:44", "2015-04-26 05:00:00"], utc=True)
    j = pd.DataFrame({"t": t, "isc_event_id": ["ISC_1", "ISC_1", None],
                      "isc_t": pd.to_datetime(["2015-04-26 04:58:43.5"] * 2 + [None], utc=True)})
    kept, dropped = drop_duplicates(j)
    assert len(kept) == 2 and len(dropped) == 1
    assert kept["t"].iloc[0] == t[1]
