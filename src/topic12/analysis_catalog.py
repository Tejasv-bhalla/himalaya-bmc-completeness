"""Build the analysis catalogue for BMC from the Phase 4 decisions (D07, D08, D09, D23).

- Region (D08): band from 50 km south to 250 km north of the Himalayan front (HimaTibetMap),
  events beyond the ends of the front excluded.
- Period (D09): 1999-2010, 2011-2019, 2020-2024.
- Magnitude (D07): per event, NDI's ML if ISC holds one for the same event; otherwise NDI's MD
  (the NCS archive label "MC", MD - ML = -0.05 +- 0.28, not corrected); otherwise the published value.
- Aftershock flag (D23): within AS_DAYS days and AS_KM km after a mainshock of M >= AS_MAG in the band.
  Kept in the baseline; used to drop events in a sensitivity run.

Outputs: data/processed/analysis_catalog.csv, data/processed/region_band.geojson,
outputs/analysis_catalog/{summary.csv, manifest.json}
Run:  python -m topic12.analysis_catalog
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from .bmc import dist_km
from .paths import INTERIM, OUTPUTS, PROCESSED, band_km, bmc_epochs, load_config
from .provenance import write_manifest
from .region import (along_arc, front_line, front_segments, in_study_region, polygon_lonlat, signed_distance,
                     study_region_polygon)

OUT = OUTPUTS / "analysis_catalog"
SOUTH_KM, NORTH_KM = band_km()      # config/study.yaml region.band_km (D08)
EPOCHS = bmc_epochs()               # config/study.yaml periods.bmc_epochs (D09)
AS_MAG, AS_DAYS, AS_KM = 7.0, 90, 150.0
MATCH_S, MATCH_KM = 5.0, 50.0


def load_ncs() -> pd.DataFrame:
    d = pd.read_csv(PROCESSED / "events_ncs.csv", dtype={"qc_flags": str}, low_memory=False)
    d["qc_flags"] = d["qc_flags"].fillna("")
    d = d[~d["qc_flags"].str.contains("bad_time|pre_1900|future_time|bad_coords|outside_window")]
    d = d[(d["year"] >= EPOCHS[0][0]) & (d["year"] <= EPOCHS[-1][1]) & d["magnitude"].notna()].copy()
    d["t"] = pd.to_datetime(d["origin_time_utc"], utc=True)
    return d


def select_region(d: pd.DataFrame) -> tuple[pd.DataFrame, object]:
    line = front_line()
    poly = study_region_polygon(SOUTH_KM, NORTH_KM)
    d["dist_front_km"] = signed_distance(d["lon"].to_numpy(), d["lat"].to_numpy(), line)
    aa = along_arc(d["lon"].to_numpy(), d["lat"].to_numpy(), line)
    d["along_arc_km"] = aa
    keep = in_study_region(d["lon"].to_numpy(), d["lat"].to_numpy(), SOUTH_KM, NORTH_KM, line)
    return d[keep].copy(), poly


def ndi_lookup(d: pd.DataFrame) -> pd.DataFrame:
    """Attach NDI ML / MD / MW reported to ISC for the same event (nearest origin within 5 s and 50 km)."""
    m = pd.read_csv(INTERIM / "ndi_magnitudes.csv")
    m["mag_type"] = m["mag_type"].str.upper()
    m["t"] = pd.to_datetime(m["time"], utc=True, errors="coerce")
    ev = (m.pivot_table(index="isc_event_id", columns="mag_type", values="mag", aggfunc="first")
          .reindex(columns=["ML", "MD", "MW"]))
    org = m.groupby("isc_event_id")[["t", "lat", "lon"]].first()
    ev = ev.join(org).dropna(subset=["t"]).sort_values("t").reset_index()
    ev = ev.rename(columns={"ML": "ndi_ML", "MD": "ndi_MD", "MW": "ndi_MW", "lat": "isc_lat", "lon": "isc_lon"})
    ev["isc_t"] = ev["t"]
    j = pd.merge_asof(d.sort_values("t"), ev, on="t", direction="nearest",
                      tolerance=pd.Timedelta(seconds=MATCH_S))
    far = dist_km_rows(j["lon"], j["lat"], j["isc_lon"], j["isc_lat"]) > MATCH_KM
    j.loc[far, ["isc_event_id", "ndi_ML", "ndi_MD", "ndi_MW", "isc_t"]] = np.nan
    return j


def dist_km_rows(lon1, lat1, lon2, lat2) -> np.ndarray:
    out = np.full(len(lon1), np.inf)
    ok = lon2.notna().to_numpy()
    for i in np.nonzero(ok)[0]:
        out[i] = dist_km(lon1.iloc[i], lat1.iloc[i], np.array([lon2.iloc[i]]), np.array([lat2.iloc[i]]),
                         "haversine")[0]
    return out


def harmonise(j: pd.DataFrame) -> pd.DataFrame:
    j["mag_analysis"] = j["magnitude"]
    j["mag_analysis_source"] = "published " + j["mag_type"].astype(str)
    md = j["ndi_MD"].notna()
    j.loc[md, "mag_analysis"] = j.loc[md, "ndi_MD"]
    j.loc[md, "mag_analysis_source"] = "NDI MD"
    ml = j["ndi_ML"].notna()
    j.loc[ml, "mag_analysis"] = j.loc[ml, "ndi_ML"]
    j.loc[ml, "mag_analysis_source"] = "NDI ML"
    # published ML / Mc are the same NDI values when no ISC match exists
    pub_ml = ~ml & ~md & (j["mag_type"] == "ML")
    j.loc[pub_ml, "mag_analysis_source"] = "published ML (no ISC match)"
    pub_md = ~ml & ~md & (j["mag_type"] == "Mc")
    j.loc[pub_md, "mag_analysis_source"] = "published MD (no ISC match)"
    return j


def flag_aftershocks(j: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    ms = j[j["magnitude"] >= AS_MAG].sort_values("t")
    j["aftershock_window"] = False
    j["mainshock_id"] = None
    for _, s in ms.iterrows():
        dt = (j["t"] - s["t"]).dt.total_seconds() / 86400
        near = dist_km(s["lon"], s["lat"], j["lon"].to_numpy(), j["lat"].to_numpy(), "haversine") <= AS_KM
        hit = (dt > 0) & (dt <= AS_DAYS) & near
        j.loc[hit, "aftershock_window"] = True
        # overlapping windows (e.g. Gorkha 2015-04-25 and its M7.3 aftershock): the earliest mainshock keeps it
        j.loc[hit & j["mainshock_id"].isna(), "mainshock_id"] = s["event_id"]
    mains = ms[["event_id", "origin_time_utc", "lat", "lon", "magnitude", "mag_type"]].copy()
    mains["n_flagged"] = [int((j["mainshock_id"] == e).sum()) for e in mains["event_id"]]
    return j, mains


def drop_duplicates(j: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """NCS sometimes lists one earthquake twice (seconds apart, a few km apart). Two NCS rows matched to
    the same ISC event are one event: keep the row closest in time to the ISC origin."""
    j = j.sort_values("t")
    has = j["isc_event_id"].notna()
    dup = has & j.duplicated(subset="isc_event_id", keep=False)
    if not dup.any():
        return j, j.iloc[0:0]
    g = j[dup].copy()
    g["_dt"] = (g["t"] - g["isc_t"]).abs()
    keep_idx = g.sort_values("_dt").groupby("isc_event_id").head(1).index
    drop = g.index.difference(keep_idx)
    return j.drop(index=drop), j.loc[drop]


def main() -> None:
    d = load_ncs()
    n_all = len(d)
    d, poly = select_region(d)
    j, dropped = drop_duplicates(harmonise(ndi_lookup(d)))
    j["epoch"] = pd.cut(j["year"], [a - 1 for a, _ in EPOCHS] + [EPOCHS[-1][1]],
                        labels=[f"{a}-{b}" for a, b in EPOCHS]).astype(str)
    j, mains = flag_aftershocks(j)

    cols = ["event_id", "origin_time_utc", "year", "epoch", "lat", "lon", "depth_km",
            "magnitude", "mag_type", "mag_analysis", "mag_analysis_source",
            "ndi_ML", "ndi_MD", "ndi_MW", "isc_event_id", "dist_front_km", "along_arc_km",
            "aftershock_window", "mainshock_id", "qc_flags", "raw_file", "raw_file_sha256"]
    j = j.sort_values("t")[cols]
    j.to_csv(PROCESSED / "analysis_catalog.csv", index=False)

    ring = polygon_lonlat(poly)
    gj = {"type": "FeatureCollection", "features": [{
        "type": "Feature",
        "properties": {"name": f"Himalayan front band -{SOUTH_KM:.0f}/+{NORTH_KM:.0f} km",
                       "front": "HimaTibetMap: " + ", ".join(sorted({s['name'] for s in front_segments()})),
                       "decision": "D08"},
        "geometry": {"type": "Polygon", "coordinates": [ring.round(5).tolist()]}}]}
    (PROCESSED / "region_band.geojson").write_text(json.dumps(gj))

    OUT.mkdir(parents=True, exist_ok=True)
    s = (j.groupby(["epoch", "mag_analysis_source"]).size().unstack(fill_value=0))
    s["total"] = s.sum(axis=1)
    s["aftershock_window"] = j.groupby("epoch")["aftershock_window"].sum()
    s.to_csv(OUT / "summary.csv")
    mains.to_csv(OUT / "mainshocks.csv", index=False)
    dropped[["event_id", "origin_time_utc", "lat", "lon", "magnitude", "isc_event_id"]].to_csv(
        OUT / "dropped_duplicates.csv", index=False)
    diff = (j["mag_analysis"] - j["magnitude"])
    write_manifest(OUT, [PROCESSED / "events_ncs.csv", INTERIM / "ndi_magnitudes.csv",
                         PROCESSED / "analysis_catalog.csv", PROCESSED / "region_band.geojson"],
                   {"band_km": [SOUTH_KM, NORTH_KM], "epochs": EPOCHS,
                    "aftershock": {"min_mag": AS_MAG, "days": AS_DAYS, "km": AS_KM},
                    "match": {"seconds": MATCH_S, "km": MATCH_KM},
                    "study_config": load_config("study")["region"]})
    print(f"NCS 1999-2024 with magnitude: {n_all}; in band: {len(j)} (after dropping {len(dropped)} duplicates)")
    print(s.to_string())
    print("\nchanged magnitude:", int((diff.abs() > 1e-9).sum()), "events; change by source:")
    print(j.assign(diff=diff).groupby("mag_analysis_source")["diff"].describe()[["count", "mean", "min", "max"]]
          .round(2).to_string())
    print("\nmainshocks:\n", mains.to_string(index=False))


if __name__ == "__main__":
    main()
