"""Phase 3 station audit: which NCS stations were operating when, and how far events are from them.

Two station sources are compared:
  inventory  - NCS ob_network page (stations operating today, with installation dates)
  picks      - stations with NDI-reported phase readings in sampled ISC Bulletin weeks
               (shows what NCS actually used each year, including closed stations)

Outputs (outputs/audit_stations/): tables/*.csv, figures/*.png, manifest.json, and
data/processed/stations_by_epoch.csv (the station list per epoch used by BMC).
Run:  python -m topic12.station_audit
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .bmc import dist_km, kth_nearest, make_grid
from .paths import INTERIM, OUTPUTS, PROCESSED, bmc_epochs
from .provenance import write_manifest

OUT = OUTPUTS / "audit_stations"
EPOCHS = bmc_epochs()   # config/study.yaml periods.bmc_epochs (D09)
MIN_YEAR_SHARE = 0.5   # station counts for an epoch if it reported in >= this share of the epoch's years
KS = (3, 4, 5)
ARC_BOX = [72.0, 97.0, 26.0, 37.0]   # diagnostic map extent (lon_min, lon_max, lat_min, lat_max)


def load_inventory() -> pd.DataFrame:
    s = pd.read_csv(PROCESSED / "stations_ncs.csv", parse_dates=["installed", "upgraded"])
    return s


def station_years(picks: pd.DataFrame) -> pd.DataFrame:
    """One row per station and year with the number of NDI picks and number of events picked."""
    g = picks.groupby(["sta", "year"]).agg(n_picks=("arrid", "size"), n_events=("origin_id", "nunique"))
    return g.reset_index()


def pick_coords(picks: pd.DataFrame) -> pd.DataFrame:
    """Station coordinates as given in ISC phase lines (median over picks; spread kept as a check)."""
    g = picks.groupby("sta").agg(lat=("lat", "median"), lon=("lon", "median"),
                                 lat_spread=("lat", lambda x: x.max() - x.min()),
                                 lon_spread=("lon", lambda x: x.max() - x.min()),
                                 first_year=("year", "min"), last_year=("year", "max"),
                                 n_years=("year", "nunique"), n_picks=("arrid", "size"))
    return g.reset_index()


def compare(inv: pd.DataFrame, pc: pd.DataFrame) -> pd.DataFrame:
    m = pc.merge(inv[["code", "name", "state", "lat", "lon", "installed", "upgraded"]],
                 left_on="sta", right_on="code", how="outer", suffixes=("_isc", "_inv"))
    m["sta"] = m["sta"].fillna(m["code"])
    m["in_inventory"] = m["code"].notna()
    m["in_picks"] = m["first_year"].notna()
    ok = m["in_inventory"] & m["in_picks"]
    m["coord_diff_km"] = np.nan
    m.loc[ok, "coord_diff_km"] = [
        float(dist_km(a, b, np.array([c]), np.array([d]), "haversine")[0])
        for a, b, c, d in m.loc[ok, ["lon_isc", "lat_isc", "lon_inv", "lat_inv"]].to_numpy()]
    m["install_year"] = m["installed"].dt.year
    m["picked_before_install"] = ok & (m["first_year"] < m["install_year"])
    return m


def stations_by_epoch(sy: pd.DataFrame, pc: pd.DataFrame, inv: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for a, b in EPOCHS:
        yrs = b - a + 1
        e = sy[(sy["year"] >= a) & (sy["year"] <= b)].groupby("sta")["year"].nunique()
        for sta, ny in e.items():
            c = pc.loc[pc["sta"] == sta].iloc[0]
            rows.append({"epoch": f"{a}-{b}", "source": "picks", "code": sta, "lat": c["lat"], "lon": c["lon"],
                         "years_reporting": int(ny), "share_years": ny / yrs,
                         "selected": ny / yrs >= MIN_YEAR_SHARE})
        for _, s in inv[inv["installed"].dt.year <= b].iterrows():
            rows.append({"epoch": f"{a}-{b}", "source": "inventory_installed_by_end", "code": s["code"],
                         "lat": s["lat"], "lon": s["lon"], "years_reporting": np.nan,
                         "share_years": np.nan, "selected": True})
    return pd.DataFrame(rows)


def event_dk(ncs: pd.DataFrame, sbe: pd.DataFrame) -> pd.DataFrame:
    """kth-nearest station distance at each NCS event, per epoch and station source."""
    rows = []
    for a, b in EPOCHS:
        ev = ncs[(ncs["year"] >= a) & (ncs["year"] <= b)]
        for src in ("picks", "inventory_installed_by_end"):
            st = sbe[(sbe["epoch"] == f"{a}-{b}") & (sbe["source"] == src) & sbe["selected"]]
            for k in KS:
                d = kth_nearest(ev[["lon", "lat"]], st, k, "haversine")
                rows.append({"epoch": f"{a}-{b}", "source": src, "k": k, "n_stations": len(st),
                             "n_events": len(ev), "median_km": np.nanmedian(d),
                             "p90_km": np.nanpercentile(d, 90), "max_km": np.nanmax(d)})
    return pd.DataFrame(rows)


def match_by_cell(cell_deg: float = 1.0) -> pd.DataFrame:
    """Share of ISC events (1999-2024) that also appear in NCS, per cell and magnitude band (D06)."""
    m = pd.read_csv(OUTPUTS / "audit_catalogs" / "tables" / "match_all_isc_1999_2024.csv")
    m = m[m["isc_mag"].notna()]
    m["cell_lon"] = np.floor(m["lon"] / cell_deg) * cell_deg + cell_deg / 2
    m["cell_lat"] = np.floor(m["lat"] / cell_deg) * cell_deg + cell_deg / 2
    m["mband"] = pd.cut(m["isc_mag"], [-np.inf, 3.5, 4.5, np.inf], labels=["M<3.5", "3.5-4.5", "M>=4.5"],
                        right=False)
    g = m.groupby(["cell_lon", "cell_lat", "mband"], observed=True)["matched"].agg(["size", "mean"])
    return g.rename(columns={"size": "n_isc", "mean": "share_in_ncs"}).reset_index()


def figures(sy, cmp_, sbe, ncs, inv, cells, figdir) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figdir.mkdir(parents=True, exist_ok=True)

    # 1. number of stations per year: reporting in samples vs inventory installed by that year
    years = np.arange(1999, 2025)
    n_pick = sy.groupby("year")["sta"].nunique().reindex(years, fill_value=0)
    n_inv = [(inv["installed"].dt.year <= y).sum() for y in years]
    closed = cmp_[cmp_["in_picks"] & ~cmp_["in_inventory"]]
    n_closed = [((closed["first_year"] <= y) & (closed["last_year"] >= y)).sum() for y in years]
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(years, n_pick, "o-", label="stations with NDI picks in sampled weeks (ISC)")
    ax.plot(years, n_inv, "s--", label="current NCS inventory, installed by that year")
    ax.bar(years, n_closed, color="#fdae6b", alpha=0.7, label="reporting, but not in today's inventory")
    ax.set_ylabel("number of stations")
    ax.set_title("NCS stations by year: what actually reported vs what today's inventory implies (real data)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(figdir / "01_stations_per_year.png", dpi=150)
    plt.close(fig)

    # 2. station maps per epoch with NCS events
    fig, axs = plt.subplots(1, 3, figsize=(16, 5.2), sharey=True)
    for ax, (a, b) in zip(axs, EPOCHS):
        ev = ncs[(ncs["year"] >= a) & (ncs["year"] <= b)]
        ax.scatter(ev["lon"], ev["lat"], s=1, c="0.7", label=f"NCS events (n={len(ev)})")
        st = sbe[(sbe["epoch"] == f"{a}-{b}") & (sbe["source"] == "picks")]
        sel = st[st["selected"]]
        ax.scatter(sel["lon"], sel["lat"], marker="^", s=30, c="#d94801", ec="k", lw=0.3,
                   label=f"reporting >= {MIN_YEAR_SHARE:.0%} of years (n={len(sel)})")
        ax.scatter(st.loc[~st["selected"], "lon"], st.loc[~st["selected"], "lat"], marker="^", s=18,
                   facecolor="none", ec="#d94801", lw=0.6, label=f"reporting less often (n={(~st['selected']).sum()})")
        ax.set_xlim(ARC_BOX[0] - 4, ARC_BOX[1] + 1)
        ax.set_ylim(ARC_BOX[2] - 6, ARC_BOX[3] + 1)
        ax.set_aspect(1 / np.cos(np.deg2rad(30)))
        ax.set_title(f"{a}–{b}")
        ax.set_xlabel("longitude")
        ax.legend(fontsize=7, loc="lower right")
    axs[0].set_ylabel("latitude")
    fig.suptitle("NCS stations that reported to ISC, per epoch (sampled weeks), with NCS events", fontsize=11)
    fig.tight_layout()
    fig.savefig(figdir / "02_station_maps_by_epoch.png", dpi=150)
    plt.close(fig)

    # 3. d4 maps per epoch on a 0.25 deg grid
    grid = make_grid(ARC_BOX, 0.25)
    fig, axs = plt.subplots(1, 3, figsize=(16, 4.6), sharey=True)
    for ax, (a, b) in zip(axs, EPOCHS):
        st = sbe[(sbe["epoch"] == f"{a}-{b}") & (sbe["source"] == "picks") & sbe["selected"]]
        d4 = kth_nearest(grid, st, 4, "haversine")
        im = ax.scatter(grid["lon"], grid["lat"], c=d4, s=9, marker="s", cmap="viridis_r",
                        vmin=0, vmax=600)
        ax.scatter(st["lon"], st["lat"], marker="^", s=14, c="w", ec="k", lw=0.4)
        ax.set_xlim(ARC_BOX[0], ARC_BOX[1])
        ax.set_ylim(ARC_BOX[2], ARC_BOX[3])
        ax.set_aspect(1 / np.cos(np.deg2rad(31)))
        ax.set_title(f"{a}–{b}: d4 (km)")
    fig.suptitle("Distance to the 4th-nearest reporting NCS station, per epoch", fontsize=11)
    fig.colorbar(im, ax=axs, label="d4 (km)", shrink=0.8)
    fig.savefig(figdir / "03_d4_maps_by_epoch.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 4. share of ISC events also in NCS, per 1 deg cell
    fig, axs = plt.subplots(1, 3, figsize=(16, 4.6), sharey=True)
    for ax, mb in zip(axs, ["M<3.5", "3.5-4.5", "M>=4.5"]):
        c = cells[(cells["mband"] == mb) & (cells["n_isc"] >= 5)]
        im = ax.scatter(c["cell_lon"], c["cell_lat"], c=c["share_in_ncs"], s=60, marker="s",
                        cmap="RdYlBu", vmin=0, vmax=1)
        ax.set_xlim(70, 98)
        ax.set_ylim(24, 38)
        ax.set_aspect(1 / np.cos(np.deg2rad(31)))
        ax.set_title(f"ISC {mb}, 1999–2024")
    fig.suptitle("Share of ISC events also in NCS, per 1° cell (cells with >= 5 ISC events)", fontsize=11)
    fig.colorbar(im, ax=axs, label="share of ISC events also in NCS", shrink=0.8)
    fig.savefig(figdir / "04_isc_in_ncs_share_by_cell.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    inv = load_inventory()
    picks = pd.read_csv(INTERIM / "ndi_picks.csv")
    ncs = pd.read_csv(PROCESSED / "events_ncs.csv", dtype={"qc_flags": str})
    ncs["qc_flags"] = ncs["qc_flags"].fillna("")
    ncs = ncs[~ncs["qc_flags"].str.contains("bad_time|pre_1900|future_time|bad_coords|outside_window")]
    ncs = ncs[(ncs["year"] >= 1999) & (ncs["year"] <= 2024)]

    sy = station_years(picks)
    pc = pick_coords(picks)
    cmp_ = compare(inv, pc)
    sbe = stations_by_epoch(sy, pc, inv)
    dk = event_dk(ncs, sbe)
    cells = match_by_cell()

    tdir = OUT / "tables"
    tdir.mkdir(parents=True, exist_ok=True)
    sy.pivot(index="sta", columns="year", values="n_picks").fillna(0).astype(int).to_csv(
        tdir / "station_year_picks.csv")
    cmp_.to_csv(tdir / "inventory_vs_picks.csv", index=False)
    sbe.to_csv(tdir / "stations_by_epoch.csv", index=False)
    dk.to_csv(tdir / "event_dk_by_epoch.csv", index=False)
    cells.to_csv(tdir / "isc_in_ncs_share_by_cell.csv", index=False)
    sbe[(sbe["source"] == "picks") & sbe["selected"]].to_csv(PROCESSED / "stations_by_epoch.csv", index=False)
    figures(sy, cmp_, sbe, ncs, inv, cells, OUT / "figures")
    write_manifest(OUT, [PROCESSED / "stations_ncs.csv", INTERIM / "ndi_picks.csv",
                         PROCESSED / "events_ncs.csv"],
                   {"epochs": EPOCHS, "min_year_share": MIN_YEAR_SHARE, "k": KS,
                    "sampling": "days 1-7 of Jan/Apr/Jul/Oct each year"})

    print("stations reporting per year:\n", sy.groupby("year")["sta"].nunique().to_string())
    print("\ninventory vs picks:", cmp_[["in_inventory", "in_picks"]].value_counts().to_dict())
    both = cmp_[cmp_["in_inventory"] & cmp_["in_picks"]]
    print("coord diff km (both):", both["coord_diff_km"].describe().round(2).to_dict())
    print("picked before inventory install year:", int(cmp_["picked_before_install"].sum()))
    print("\n", sbe.groupby(["epoch", "source"])["selected"].agg(["size", "sum"]).to_string())
    print("\n", dk.round(0).to_string())


if __name__ == "__main__":
    main()
