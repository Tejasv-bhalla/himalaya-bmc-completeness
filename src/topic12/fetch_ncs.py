"""Download the NCS earthquake archive for the study window.

The archive (https://riseq.seismo.gov.in/riseq/earthquake/archive) has no API. Its search
form is POSTed with a session cookie. Observed behaviour (2026-11-25):
  * region rectangle and magnitude filters work; the date filter has no effect;
  * at most 10,000 events are returned per query;
  * events are listed in an HTML table: time (UTC), lat, lon, depth, magnitude[type], location.
So the window is split into tiles, recursively, until each query returns < 10,000 rows.
Every raw response is saved and logged. Run:  python -m topic12.fetch_ncs
"""

from __future__ import annotations

import html
import re
import time
from pathlib import Path

import pandas as pd
import requests

from .paths import INTERIM, RAW, load_config
from .provenance import log_fetch

PAGE = "https://riseq.seismo.gov.in/riseq/earthquake/archive"
POST = "https://riseq.seismo.gov.in/riseq/Earthquake/archive"
CAP = 10_000
OUT = RAW / "ncs"
ROW = re.compile(
    r"<tr>\s*<td>([^<]*UTC)</td>\s*<td>([^<]*)</td>\s*<td>([^<]*)</td>\s*<td>([^<]*)</td>"
    r"\s*<td>([^<]*)</td>\s*<td>([^<]*)</td>\s*</tr>",
    re.S,
)
FEATURE = re.compile(r'"properties":\{"date"')


def parse_table(text: str) -> pd.DataFrame:
    rows = []
    for t, la, lo, dep, mag, loc in ROW.findall(text):
        mag = mag.strip()
        m = re.match(r"^\s*(-?[\d.]+)\s*(?:\[([^\]]*)\])?", mag)
        rows.append({
            "time_raw": t.strip(), "lat_raw": la.strip(), "lon_raw": lo.strip(),
            "depth_raw": dep.strip(), "mag_raw": mag,
            "mag": float(m.group(1)) if m else None, "mag_type": (m.group(2) or "") if m else "",
            "location": html.unescape(loc.strip()),
        })
    return pd.DataFrame(rows)


class NCSClient:
    def __init__(self, pause_s: float = 2.0):
        self.s = requests.Session()
        self.s.headers["User-Agent"] = "academic-research-client (ESN-599 coursework)"
        self.pause = pause_s
        r = self.s.get(PAGE, timeout=60)
        r.raise_for_status()

    def query(self, box: tuple[float, float, float, float], tag: str) -> tuple[pd.DataFrame, Path]:
        lat1, lat2, lon1, lon2 = box
        params = {
            "region": "C", "region_lat_1": lat1, "region_lat_2": lat2,
            "region_long_1": lon1, "region_long_2": lon2,
            "start_time": "01-01-1900", "end_time": time.strftime("%d-%m-%Y"),
            "magnitude-min": 0, "magnitude-max": 10, "depth-min": 0, "depth-max": 800,
            "timezone": 1, "submit": "Apply",  # timezone 1 = UTC
        }
        for attempt in range(4):
            try:
                r = self.s.post(POST, data=params, timeout=(30, 600), headers={"Referer": PAGE})
                break
            except requests.RequestException:
                if attempt == 3:
                    raise
                time.sleep(10 * (attempt + 1))
        out = OUT / f"ncs_{tag}.html"
        out.write_bytes(r.content)
        df = parse_table(r.text)
        n_feat = len(FEATURE.findall(r.text))
        log_fetch(POST, params, r.status_code, out,
                  note=f"table_rows={len(df)} map_features={n_feat} cap={CAP}")
        if len(df) != n_feat:
            print(f"  WARNING {tag}: table rows {len(df)} != map features {n_feat}")
        time.sleep(self.pause)
        return df, out


def fetch_tiled(client: NCSClient, box, tag: str = "t", depth: int = 0) -> list[pd.DataFrame]:
    df, path = client.query(box, tag)
    print(f"{'  ' * depth}{tag} {box}: {len(df)} events")
    if len(df) < CAP:
        df["raw_file"] = path.name
        df["tile"] = tag
        return [df]
    if depth > 6:
        raise RuntimeError(f"tile {tag} still capped after 6 splits")
    lat1, lat2, lon1, lon2 = box
    mlat, mlon = (lat1 + lat2) / 2, (lon1 + lon2) / 2
    parts = []
    for i, sub in enumerate([(lat1, mlat, lon1, mlon), (lat1, mlat, mlon, lon2),
                             (mlat, lat2, lon1, mlon), (mlat, lat2, mlon, lon2)]):
        parts += fetch_tiled(client, sub, f"{tag}{i}", depth + 1)
    return parts


def parse_saved() -> list[pd.DataFrame]:
    """Rebuild from saved responses: keep only leaf tiles (tiles that hit the cap were split)."""
    parts = []
    for p in sorted(OUT.glob("ncs_*.html")):
        df = parse_table(p.read_text(encoding="utf-8", errors="replace"))
        if len(df) < CAP:
            df["raw_file"] = p.name
            df["tile"] = p.stem.removeprefix("ncs_")
            parts.append(df)
    return parts


def main(parse_only: bool = False) -> pd.DataFrame:
    OUT.mkdir(parents=True, exist_ok=True)
    if parse_only:
        parts = parse_saved()
    else:
        w = load_config("study")["region"]["download_window"]
        box = (w["min_lat"], w["max_lat"], w["min_lon"], w["max_lon"])
        parts = fetch_tiled(NCSClient(), box)
    df = pd.concat(parts, ignore_index=True)
    n_all = len(df)
    key = ["time_raw", "lat_raw", "lon_raw", "depth_raw", "mag_raw"]
    df = df.drop_duplicates(subset=key)  # events on shared tile edges appear twice
    print(f"total rows {n_all}, after removing tile-edge duplicates {len(df)}")
    INTERIM.mkdir(parents=True, exist_ok=True)
    df.to_csv(INTERIM / "ncs_events_raw.csv", index=False)
    return df


if __name__ == "__main__":
    import sys
    main(parse_only="--parse-only" in sys.argv)
