"""Download the ISC Bulletin (full, not Reviewed-only) for the study window, one year per request.

FDSN event service: https://www.isc.ac.uk/fdsnws/event/1/query
format=text works (pipe-separated, one preferred origin + magnitude per event), although the
documentation lists only xml/isf/isf2. Default limit 40,000 per request; each year is far
below this, which is checked. Run:  python -m topic12.fetch_isc [start_year end_year]
"""

from __future__ import annotations

import sys
import time

import requests

from .paths import RAW, load_config
from .provenance import log_fetch

URL = "https://www.isc.ac.uk/fdsnws/event/1/query"
LIMIT = 40_000
OUT = RAW / "isc"


def fetch_year(s: requests.Session, year: int, w: dict) -> int:
    params = {
        "starttime": f"{year}-01-01T00:00:00", "endtime": f"{year + 1}-01-01T00:00:00",
        "minlatitude": w["min_lat"], "maxlatitude": w["max_lat"],
        "minlongitude": w["min_lon"], "maxlongitude": w["max_lon"],
        "format": "text", "limit": LIMIT,
    }
    out = OUT / f"isc_{year}.txt"
    for attempt in range(4):
        try:
            r = s.get(URL, params=params, timeout=(30, 600))
            if r.status_code in (200, 204):
                break
        except requests.RequestException:
            pass
        time.sleep(15 * (attempt + 1))
    out.write_bytes(r.content)
    n = sum(1 for line in r.text.splitlines() if line.strip() and not line.startswith("#"))
    log_fetch(URL, params, r.status_code, out, note=f"rows={n} limit={LIMIT}")
    if n >= LIMIT:
        raise RuntimeError(f"{year}: {n} rows hit the limit; split the request")
    return n


def main(start: int = 1970, end: int | None = None) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    end = end or int(time.strftime("%Y"))
    w = load_config("study")["region"]["download_window"]
    s = requests.Session()
    s.headers["User-Agent"] = "academic-research-client (ESN-599 coursework)"
    for y in range(start, end + 1):
        print(y, fetch_year(s, y, w))
        time.sleep(1)


if __name__ == "__main__":
    args = [int(a) for a in sys.argv[1:]]
    main(*args)
