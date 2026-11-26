"""All magnitudes reported by NDI per event (ISC QuakeML, includeallmagnitudes), to test whether
NCS coda/duration magnitudes (MD, shown as "MC" in the NCS archive) and ML are on the same scale (D07).

Raw: data/raw/isc_mags/<yyyy>_h<1|2>.xml.gz.  Parsed: data/interim/ndi_magnitudes.csv
Run:  python -m topic12.fetch_isc_mags [--parse-only]
"""

from __future__ import annotations

import gzip
import sys
import time
import xml.etree.ElementTree as ET

import pandas as pd
import requests

from .paths import INTERIM, RAW
from .provenance import log_fetch, sha256_file

URL = "https://www.isc.ac.uk/fdsnws/event/1/query"
UA = {"User-Agent": "academic-research-client (ESN-599 coursework)"}
# "": original arc box; "_west": strip added after review so the box covers the whole study band (to 70.99E)
BOXES = {"": {"minlatitude": 26, "maxlatitude": 36, "minlongitude": 73, "maxlongitude": 97},
         "_west": {"minlatitude": 26, "maxlatitude": 36, "minlongitude": 70, "maxlongitude": 73}}
YEARS = range(1999, 2025)
OUT = RAW / "isc_mags"
NS = {"q": "http://quakeml.org/xmlns/quakeml/1.2", "b": "http://quakeml.org/xmlns/bed/1.2"}


def download() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for (suffix, box), y in ((bx, y) for bx in BOXES.items() for y in YEARS):
        for h, (a, b) in enumerate((("01-01", "07-01"), ("07-01", "12-31T23:59:59")), start=1):
            p = OUT / f"{y}_h{h}{suffix}.xml.gz"
            if p.exists():
                continue
            q = {**box, "starttime": f"{y}-{a}", "endtime": f"{y}-{b}", "includeallmagnitudes": "true"}
            r = None
            for attempt in range(4):
                try:
                    r = requests.get(URL, params=q, headers=UA, timeout=600)
                    if r.status_code in (200, 204):
                        break
                except requests.RequestException:
                    pass
                time.sleep(30 * (attempt + 1))
            if r is None or r.status_code not in (200, 204):
                log_fetch(URL, q, getattr(r, "status_code", None), None, "FAILED after retries")
                print(f"{y} h{h} FAILED", flush=True)
                continue
            p.write_bytes(gzip.compress(r.content))
            log_fetch(URL, q, r.status_code, p, "ISC QuakeML with all magnitudes (gzip of response)")
            print(f"{y} h{h}{suffix} {len(r.content)/1e6:.1f} MB", flush=True)
            time.sleep(3)


def parse() -> pd.DataFrame:
    rows = []
    for p in sorted(OUT.glob("*.xml.gz")):
        raw = gzip.decompress(p.read_bytes())
        if not raw.strip():
            continue
        h = sha256_file(p)
        for e in ET.fromstring(raw).iter(f"{{{NS['b']}}}event"):
            eid = e.get("publicID", "").split("evid=")[-1]
            pref = e.findtext("b:preferredMagnitudeID", namespaces=NS)
            orig = {o.get("publicID"): o for o in e.findall("b:origin", NS)}
            for m in e.findall("b:magnitude", NS):
                if m.findtext("b:creationInfo/b:author", namespaces=NS) != "NDI":
                    continue
                o = orig.get(m.findtext("b:originID", namespaces=NS))
                rows.append({
                    "isc_event_id": "ISC_" + eid, "mag_type": m.findtext("b:type", namespaces=NS),
                    "mag": float(m.findtext("b:mag/b:value", namespaces=NS)),
                    "is_preferred": m.get("publicID") == pref,
                    "time": o.findtext("b:time/b:value", namespaces=NS) if o is not None else None,
                    "lat": float(o.findtext("b:latitude/b:value", namespaces=NS)) if o is not None else None,
                    "lon": float(o.findtext("b:longitude/b:value", namespaces=NS)) if o is not None else None,
                    "raw_file": f"isc_mags/{p.name}", "raw_file_sha256": h,
                })
    d = pd.DataFrame(rows)
    # an event on a shared box edge (73E) or half-year boundary can appear in two files
    d = d.drop_duplicates(subset=["isc_event_id", "mag_type", "mag"])
    d["year"] = d["time"].str[:4].astype("Int64")
    INTERIM.mkdir(parents=True, exist_ok=True)
    d.to_csv(INTERIM / "ndi_magnitudes.csv", index=False)
    print(f"{len(d)} NDI magnitudes, {d['isc_event_id'].nunique()} events; types {d['mag_type'].value_counts().to_dict()}")
    return d


if __name__ == "__main__":
    if "--parse-only" not in sys.argv:
        download()
    parse()
