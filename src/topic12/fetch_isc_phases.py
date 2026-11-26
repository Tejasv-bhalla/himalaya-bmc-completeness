"""Sample ISC Bulletin phase readings to find which Indian (NDI) stations actually reported, by year.

The NCS station inventory lists only stations operating today. ISF2 phase lines carry the
reporting agency and the station's coordinates, so they show which stations NCS really used in
past years, including stations that have since closed.

Sampling: days 1-7 of Jan, Apr, Jul and Oct of each year (configurable), download window only.
Raw responses: data/raw/isc_phases/<yyyy>_<mm>.html.gz.  Parsed picks: data/interim/ndi_picks.csv
Run:  python -m topic12.fetch_isc_phases [--parse-only]
"""

from __future__ import annotations

import gzip
import re
import sys
import time

import pandas as pd
import requests

from .paths import INTERIM, RAW, load_config
from .provenance import log_fetch, sha256_file

URL = "https://www.isc.ac.uk/cgi-bin/web-db-run"
UA = {"User-Agent": "academic-research-client (ESN-599 coursework)"}
YEARS = range(1999, 2025)
MONTHS = (1, 4, 7, 10)
DAYS = (1, 7)  # first and last day sampled (inclusive)
OUT = RAW / "isc_phases"

EVENT = re.compile(r"^(\d{4}/\d\d/\d\d \d\d:\d\d:\d\d\.\d+)\s+.*?\s(\S+)\s+(\d+)\s*$")
# tail of an ISF2 phase line: arrid, reporter, network, location, author, agency, 3 codes, lat lon elev depth
PHASE = re.compile(
    r"^(?P<sta>\S+)\s+(?P<dist>[\d.]+)\s+.*\s(?P<arrid>\d{5,})\s+(?P<rep>\S+)\s+(?P<net>\S+)\s+(?P<loc>\S+)"
    r"\s+(?:(?P<auth>\S+)\s+(?P<agency>\S+)\s+)?\S{3}\s+\S{3}\s+\S\s+"
    r"(?P<lat>-?[\d.]+)\s+(?P<lon>-?[\d.]+)\s+(?P<elev>-?[\d.]+)\s+(?P<sdepth>-?[\d.]+)\s*$")


def params(y: int, m: int) -> dict:
    w = load_config("study")["region"]["download_window"]
    return {
        "request": "COMPREHENSIVE", "out_format": "ISF2", "searchshape": "RECT",
        "bot_lat": w["min_lat"], "top_lat": w["max_lat"], "left_lon": w["min_lon"], "right_lon": w["max_lon"],
        "start_year": y, "start_month": m, "start_day": DAYS[0], "start_time": "00:00:00",
        "end_year": y, "end_month": m, "end_day": DAYS[1], "end_time": "23:59:59",
        "req_mag_type": "Any", "req_mag_agcy": "Any", "include_phases": "on", "include_links": "off",
    }


def download() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for y in YEARS:
        for m in MONTHS:
            p = OUT / f"{y}_{m:02d}.html.gz"
            if p.exists():
                continue
            q = params(y, m)
            r = None
            for attempt in range(4):
                try:
                    r = requests.get(URL, params=q, headers=UA, timeout=300)
                    if r.status_code == 200 and ("DATA_TYPE" in r.text or "No events" in r.text):
                        break
                except requests.RequestException:
                    pass
                time.sleep(30 * (attempt + 1))
            else:
                log_fetch(URL, q, getattr(r, "status_code", None), None, "FAILED after retries")
                print(f"{y}-{m:02d} FAILED", flush=True)
                continue
            p.write_bytes(gzip.compress(r.content))
            log_fetch(URL, q, r.status_code, p, "ISC ISF2 with phases, sample week (gzip of response)")
            print(f"{y}-{m:02d} {len(r.content)/1e6:.1f} MB", flush=True)
            time.sleep(3)


def parse_file(p) -> list[dict]:
    text = re.sub(r"<[^>]*>", "", gzip.decompress(p.read_bytes()).decode("utf-8", "replace"))
    text = text.replace("&lt;", "<").replace("&gt;", ">").replace("&amp;", "&")
    rows, ev = [], None
    for line in text.splitlines():
        e = EVENT.match(line)
        if e:
            ev = {"origin_time": e.group(1), "origin_author": e.group(2), "origin_id": e.group(3)}
            continue
        ph = PHASE.match(line)
        if ph and ev is not None:
            d = ph.groupdict()
            if "NDI" in (d["auth"], d["agency"]):
                rows.append({**ev, **d, "raw_file": f"isc_phases/{p.name}"})
    return rows


def parse() -> pd.DataFrame:
    rows = []
    hashes = {}
    for p in sorted(OUT.glob("*.html.gz")):
        hashes[p.name] = sha256_file(p)
        rows += parse_file(p)
    d = pd.DataFrame(rows)
    d["raw_file_sha256"] = d["raw_file"].str.split("/").str[1].map(hashes)
    d["year"] = d["origin_time"].str[:4].astype(int)
    for c in ("lat", "lon", "elev", "dist"):
        d[c] = pd.to_numeric(d[c], errors="coerce")
    INTERIM.mkdir(parents=True, exist_ok=True)
    d.to_csv(INTERIM / "ndi_picks.csv", index=False)
    print(f"{len(d)} NDI picks from {len(hashes)} files; "
          f"{d['sta'].nunique()} stations; years {d['year'].min()}-{d['year'].max()}")
    return d


if __name__ == "__main__":
    if "--parse-only" not in sys.argv:
        download()
    parse()
