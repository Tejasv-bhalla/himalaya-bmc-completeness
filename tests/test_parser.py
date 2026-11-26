"""Parser tests on tiny hand-written samples of each provider format (not real data)."""

import pandas as pd

from topic12.fetch_ncs import FEATURE, parse_table
from topic12.parse_catalog import _flags, canon_magtype

NCS_SNIPPET = """
<tr>
                        <td>2024-12-20 22:29:05 UTC</td>
                        <td>29.28</td>
                        <td>81.59</td>
                        <td>10</td>
                        <td>4.8[ML]                        </td>
                        <td>137km ESE of Pithoragarh, Uttarakhand, India</td>
                    </tr>
<tr>
                        <td>2003-01-02 03:04:05 UTC</td>
                        <td>30.10</td>
                        <td>78.20</td>
                        <td></td>
                        <td>2.9[MC]</td>
                        <td>Tehri &amp; Garhwal</td>
                    </tr>
{"type":"Feature","properties":{"date":"2024-12-20"}}
{"type":"Feature","properties":{"date":"2003-01-02"}}
"""


def test_ncs_table_parse():
    d = parse_table(NCS_SNIPPET)
    assert len(d) == 2 == len(FEATURE.findall(NCS_SNIPPET))
    assert d.loc[0, "mag"] == 4.8 and d.loc[0, "mag_type"] == "ML"
    assert d.loc[1, "mag_type"] == "MC" and d.loc[1, "depth_raw"] == ""
    assert d.loc[1, "location"] == "Tehri & Garhwal"


def test_magtype_canonical_keeps_unknown():
    assert canon_magtype("MB") == "mb" and canon_magtype("Mb") == "mb"
    assert canon_magtype("MW") == "Mw" and canon_magtype("mb1") == "mb1"


def test_qc_flags():
    win = {"min_lat": 24, "max_lat": 38, "min_lon": 70, "max_lon": 98}
    df = pd.DataFrame({
        "origin_time_utc": pd.to_datetime(["2020-01-01", None, "1800-01-01", "2020-01-01"], utc=True),
        "lat": [30.0, 30.0, 30.0, 10.0], "lon": [80.0, 80.0, 80.0, 80.0],
        "magnitude": [3.0, None, 7.0, 3.0], "depth_km": [10.0, 10.0, None, 10.0],
        "event_type": ["earthquake", "earthquake", "earthquake", "explosion"],
    })
    f = _flags(df, win, pd.Timestamp("2026-11-26", tz="UTC"))
    assert f[0] == ""
    assert "bad_time" in f[1] and "no_magnitude" in f[1]
    assert "pre_1900" in f[2] and "no_depth" in f[2]
    assert "outside_window" in f[3] and "non_earthquake" in f[3]
