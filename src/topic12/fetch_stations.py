"""Download and parse the NCS station inventory (riseq.seismo.gov.in/riseq/ob_network).

The page lists stations operating today with installation and latest-upgrade dates. It has no
closure dates, so stations that closed earlier are not in it (see research/station_audit.md).
Outputs: data/raw/stations/ncs_ob_network.html, data/processed/stations_ncs.csv
Run:  python -m topic12.fetch_stations
"""

from __future__ import annotations

import re
from html import unescape

import pandas as pd
import requests

from .paths import PROCESSED, RAW, load_config
from .provenance import log_fetch, sha256_file

UA = {"User-Agent": "academic-research-client (ESN-599 coursework)"}
COLS = ["sr_no", "name", "code", "state", "lat_raw", "lon_raw", "elev_raw", "installed_raw",
        "upgraded_raw"]
ROW = re.compile(r"<tr>\s*" + r"\s*".join([r"<td\s*>(.*?)</td>"] * 9), re.S)


def parse_inventory(html: str) -> pd.DataFrame:
    rows = [[unescape(c).strip() for c in m.groups()] for m in ROW.finditer(html)]
    d = pd.DataFrame(rows, columns=COLS)
    d["lat"] = pd.to_numeric(d["lat_raw"], errors="coerce")
    d["lon"] = pd.to_numeric(d["lon_raw"], errors="coerce")
    d["elev_m"] = pd.to_numeric(d["elev_raw"], errors="coerce")
    for c in ("installed", "upgraded"):
        # the page mostly uses dd.mm.yyyy; a few rows use dd-mm-yyyy
        d[c] = pd.to_datetime(d[f"{c}_raw"].str.replace("-", ".", regex=False),
                              format="%d.%m.%Y", errors="coerce")
    flags = []
    for _, r in d.iterrows():
        f = []
        if pd.isna(r["lat"]) or pd.isna(r["lon"]):
            f.append("bad_coords")
        if pd.isna(r["installed"]):
            f.append("no_install_date")
        if pd.notna(r["installed"]) and pd.notna(r["upgraded"]) and r["upgraded"] < r["installed"]:
            f.append("upgrade_before_install")
        flags.append(";".join(f))
    d["qc_flags"] = flags
    d["duplicate_code"] = d["code"].duplicated(keep=False)
    return d


def main(parse_only: bool = False) -> None:
    url = load_config("study")["stations"]["ncs_inventory"]
    out = RAW / "stations" / "ncs_ob_network.html"
    out.parent.mkdir(parents=True, exist_ok=True)
    if not parse_only:
        r = requests.get(url, headers=UA, timeout=60)
        r.raise_for_status()
        out.write_bytes(r.content)
        log_fetch(url, {}, r.status_code, out, "NCS station inventory (current stations only)")
    d = parse_inventory(out.read_text(encoding="utf-8", errors="replace"))
    d["raw_file"] = "stations/ncs_ob_network.html"
    d["raw_file_sha256"] = sha256_file(out)
    PROCESSED.mkdir(parents=True, exist_ok=True)
    d.to_csv(PROCESSED / "stations_ncs.csv", index=False)
    print(f"{len(d)} stations; flags: {d['qc_flags'][d['qc_flags'] != ''].value_counts().to_dict()}; "
          f"duplicate codes: {d.loc[d['duplicate_code'], 'code'].unique().tolist()}")
    print(d["installed"].dt.year.value_counts().sort_index().to_string())


if __name__ == "__main__":
    import sys
    main(parse_only="--parse-only" in sys.argv)
