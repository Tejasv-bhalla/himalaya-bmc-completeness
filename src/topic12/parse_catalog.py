"""Parse raw NCS and ISC downloads into the project event schema (one row per event).

Nothing is silently fixed: problems become qc_flags, the original strings are kept, and every
row records the raw file it came from and that file's SHA-256.
Run:  python -m topic12.parse_catalog
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd

from .paths import INTERIM, PROCESSED, RAW, load_config
from .provenance import sha256_file

SCHEMA = [
    "event_id", "origin_time_utc", "year", "lat", "lon", "depth_km",
    "magnitude", "mag_type", "mag_type_raw", "magnitude_agency", "original_mag_value",
    "preferred_origin_agency", "event_type", "review_status", "location",
    "source_catalog", "source_record_id", "raw_file", "raw_file_sha256",
    "selection_reason", "qc_flags",
]

# Canonical magnitude-type labels; the raw label is always kept in mag_type_raw.
MAGTYPE = {"ML": "ML", "MB": "mb", "Mb": "mb", "mb": "mb", "MW": "Mw", "Mw": "Mw", "MWW": "Mw",
           "MS": "Ms", "Ms": "Ms", "MC": "Mc", "Mc": "Mc", "MD": "Md", "Md": "Md"}


def canon_magtype(t: str) -> str:
    t = (t or "").strip()
    return MAGTYPE.get(t, t)


def _flags(df: pd.DataFrame, window: dict, now: pd.Timestamp) -> pd.Series:
    f = [[] for _ in range(len(df))]

    def add(mask, name):
        for i in np.nonzero(np.asarray(mask))[0]:
            f[i].append(name)

    t = df["origin_time_utc"]
    add(t.isna(), "bad_time")
    add(t.dt.year < 1900, "pre_1900")
    add(t > now, "future_time")
    add(~df["lat"].between(-90, 90) | ~df["lon"].between(-180, 180), "bad_coords")
    add(~(df["lat"].between(window["min_lat"], window["max_lat"])
          & df["lon"].between(window["min_lon"], window["max_lon"])), "outside_window")
    add(df["magnitude"].isna(), "no_magnitude")
    add(df["depth_km"].isna(), "no_depth")
    add(df["event_type"].fillna("").str.lower().isin(["", "earthquake"]) == False, "non_earthquake")  # noqa: E712
    return pd.Series([";".join(x) for x in f], index=df.index)


def parse_ncs(window: dict, now: pd.Timestamp) -> pd.DataFrame:
    raw = pd.read_csv(INTERIM / "ncs_events_raw.csv", dtype=str)
    hashes = {p.name: sha256_file(p) for p in (RAW / "ncs").glob("*.html")}
    t = pd.to_datetime(raw["time_raw"].str.replace(" UTC", "", regex=False),
                       format="%Y-%m-%d %H:%M:%S", errors="coerce", utc=True)
    df = pd.DataFrame({
        "origin_time_utc": t,
        "lat": pd.to_numeric(raw["lat_raw"], errors="coerce"),
        "lon": pd.to_numeric(raw["lon_raw"], errors="coerce"),
        "depth_km": pd.to_numeric(raw["depth_raw"], errors="coerce"),
        "magnitude": pd.to_numeric(raw["mag"], errors="coerce"),
        "mag_type_raw": raw["mag_type"].fillna(""),
        "original_mag_value": raw["mag_raw"],
        "location": raw["location"],
        "raw_file": "ncs/" + raw["raw_file"],
    })
    df["mag_type"] = df["mag_type_raw"].map(canon_magtype)
    df["magnitude_agency"] = "NCS"
    df["preferred_origin_agency"] = "NCS"
    df["event_type"] = "earthquake"  # NCS archive lists earthquakes only; no type field
    df["review_status"] = ""
    df["source_catalog"] = "NCS"
    df["source_record_id"] = raw["time_raw"] + "|" + raw["lat_raw"] + "|" + raw["lon_raw"]
    df["raw_file_sha256"] = raw["raw_file"].map(hashes)
    df["event_id"] = "NCS_" + pd.util.hash_pandas_object(df["source_record_id"], index=False).astype(str)
    df["selection_reason"] = "NCS preferred magnitude as published"
    df["qc_flags"] = _flags(df, window, now)
    return df


ISC_COLS = ["EventID", "Time", "Latitude", "Longitude", "Depth", "Author", "Catalog",
            "Contributor", "ContributorID", "MagType", "Magnitude", "MagAuthor",
            "EventLocationName", "EventType"]


def parse_isc(window: dict, now: pd.Timestamp) -> tuple[pd.DataFrame, int]:
    parts, bad = [], 0
    for p in sorted((RAW / "isc").glob("isc_*.txt")):
        rows = []
        for line in p.read_text(encoding="utf-8", errors="replace").splitlines():
            if not line.strip() or line.startswith("#"):
                continue
            cells = line.split("|")
            if len(cells) != len(ISC_COLS):
                bad += 1
                continue
            rows.append(cells)
        d = pd.DataFrame(rows, columns=ISC_COLS)
        d["raw_file"] = f"isc/{p.name}"
        d["raw_file_sha256"] = sha256_file(p)
        parts.append(d)
    raw = pd.concat(parts, ignore_index=True)
    n0 = len(raw)
    raw = raw.drop_duplicates(subset="EventID")  # year-boundary safety
    df = pd.DataFrame({
        "event_id": "ISC_" + raw["EventID"],
        "origin_time_utc": pd.to_datetime(raw["Time"], errors="coerce", utc=True, format="ISO8601"),
        "lat": pd.to_numeric(raw["Latitude"], errors="coerce"),
        "lon": pd.to_numeric(raw["Longitude"], errors="coerce"),
        "depth_km": pd.to_numeric(raw["Depth"], errors="coerce"),
        "magnitude": pd.to_numeric(raw["Magnitude"], errors="coerce"),
        "mag_type_raw": raw["MagType"],
        "original_mag_value": raw["Magnitude"],
        "magnitude_agency": raw["MagAuthor"],
        "preferred_origin_agency": raw["Author"],
        "event_type": raw["EventType"],
        "review_status": "",  # text format does not say whether an event was reviewed
        "location": raw["EventLocationName"],
        "source_catalog": "ISC",
        "source_record_id": raw["EventID"],
        "raw_file": raw["raw_file"],
        "raw_file_sha256": raw["raw_file_sha256"],
    })
    df["mag_type"] = df["mag_type_raw"].map(canon_magtype)
    df["selection_reason"] = "ISC FDSN text: preferred origin and magnitude"
    df["qc_flags"] = _flags(df, window, now)
    return df, bad + (n0 - len(raw))


def finish(df: pd.DataFrame) -> pd.DataFrame:
    df["year"] = df["origin_time_utc"].dt.year.astype("Int64")
    df["origin_time_utc"] = df["origin_time_utc"].dt.strftime("%Y-%m-%dT%H:%M:%S.%fZ").str[:-4] + "Z"
    return df[SCHEMA].sort_values("origin_time_utc", na_position="first").reset_index(drop=True)


def main() -> None:
    window = load_config("study")["region"]["download_window"]
    now = pd.Timestamp.now(tz="UTC")
    PROCESSED.mkdir(parents=True, exist_ok=True)
    ncs = finish(parse_ncs(window, now))
    ncs.to_csv(PROCESSED / "events_ncs.csv", index=False)
    isc, dropped = parse_isc(window, now)
    isc = finish(isc)
    isc.to_csv(PROCESSED / "events_isc.csv", index=False)
    for name, d in (("NCS", ncs), ("ISC", isc)):
        flags = d["qc_flags"].str.split(";").explode()
        print(f"{name}: {len(d)} events, years {d['year'].min()}-{d['year'].max()}, "
              f"unique ids {d['event_id'].is_unique}; flags {flags[flags != ''].value_counts().to_dict()}")
    print(f"ISC malformed or duplicate lines dropped: {dropped}")


if __name__ == "__main__":
    main()
