"""Evidence for the Phase 4 decisions: study region (D08), epochs (D09), magnitude type (D07).

Outputs (outputs/phase4_options/): tables/*.csv, figures/*.png, manifest.json.
Run:  python -m topic12.phase4_options
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from .fmd import mc_val
from .paths import INTERIM, OUTPUTS, PROCESSED, RAW, band_km, bmc_epochs
from .provenance import write_manifest
from .region import along_arc, arc_polygon, front_line, front_segments, polygon_lonlat, signed_distance

OUT = OUTPUTS / "phase4_options"
BANDS = [(50, 200), (50, 250), (100, 300)]       # candidate bands compared (km south, km north of front)
EPOCHS = bmc_epochs()                            # config/study.yaml periods.bmc_epochs (D09)
SECTORS = [(0, 81, "NW (<81E)"), (81, 88, "Nepal (81-88E)"), (88, 100, "East (>88E)")]
MAG_SUBSETS = {"ML": ["ML"], "ML+Mc": ["ML", "Mc"], "ML+Mc+Mw": ["ML", "Mc", "Mw"],
               "all published": None}


def load_events(name: str) -> pd.DataFrame:
    d = pd.read_csv(PROCESSED / f"events_{name}.csv", dtype={"qc_flags": str}, low_memory=False)
    d["qc_flags"] = d["qc_flags"].fillna("")
    d = d[~d["qc_flags"].str.contains("bad_time|pre_1900|future_time|bad_coords|outside_window")]
    d = d[(d["year"] >= 1999) & (d["year"] <= 2024) & d["magnitude"].notna()].copy()
    line = front_line()
    d["dist_front_km"] = signed_distance(d["lon"].to_numpy(), d["lat"].to_numpy(), line)
    d["along_arc_km"] = along_arc(d["lon"].to_numpy(), d["lat"].to_numpy(), line)
    d["beyond_ends"] = (d["along_arc_km"] <= 0.5) | (d["along_arc_km"] >= line.length - 0.5)
    d["sector"] = pd.cut(d["lon"], [s[0] for s in SECTORS] + [SECTORS[-1][1]],
                         labels=[s[2] for s in SECTORS], right=False)
    d["epoch"] = pd.cut(d["year"], [a - 1 for a, _ in EPOCHS] + [EPOCHS[-1][1]],
                        labels=[f"{a}-{b}" for a, b in EPOCHS])
    return d


def in_band(d: pd.DataFrame, s: float, n: float) -> pd.Series:
    return (d["dist_front_km"] >= -s) & (d["dist_front_km"] <= n) & ~d["beyond_ends"]


def subset(d: pd.DataFrame, key: str) -> pd.DataFrame:
    t = MAG_SUBSETS[key]
    return d if t is None else d[d["mag_type"].isin(t)]


def tables(ncs: pd.DataFrame, isc: pd.DataFrame) -> dict[str, pd.DataFrame]:
    out = {}
    rows = []
    for s, n in BANDS:
        for name, d in (("NCS", ncs), ("ISC", isc)):
            e = d[in_band(d, s, n)]
            for (ep, sec), g in e.groupby(["epoch", "sector"], observed=False):
                rows.append({"band": f"-{s}/+{n} km", "catalog": name, "epoch": ep, "sector": sec,
                             "n_events": len(g), "n_M_lt_3": int((g["magnitude"] < 3).sum())})
    out["events_by_band_epoch_sector"] = pd.DataFrame(rows)

    e = ncs[in_band(ncs, *band_km())]               # the selected band (D08)
    rows = []
    for ep, g in e.groupby("epoch", observed=True):
        for key in MAG_SUBSETS:
            m = subset(g, key)["magnitude"].to_numpy()
            rows.append({"epoch": ep, "subset": key, "n": len(m), "share_of_all": len(m) / len(g),
                         "mc_mode": mc_val(m, "mode"), "mc_mbass": mc_val(m, "mbass"),
                         "mc_gft": mc_val(m, "gft")})
    out["regional_mc_by_mag_subset"] = pd.DataFrame(rows)
    out["magnitude_by_type"] = (e.groupby(["epoch", "mag_type"], observed=True)["magnitude"]
                                .describe(percentiles=[.1, .5, .9]).reset_index())

    rows = []
    for (y, sec), g in e.groupby(["year", "sector"], observed=False):
        m = subset(g, "ML+Mc+Mw")["magnitude"].to_numpy()
        rows.append({"year": y, "sector": sec, "n": len(m),
                     "mc_mode": mc_val(m, "mode") if len(m) >= 50 else np.nan})
    for y, g in e.groupby("year"):
        m = subset(g, "ML+Mc+Mw")["magnitude"].to_numpy()
        rows.append({"year": y, "sector": "whole arc", "n": len(m),
                     "mc_mode": mc_val(m, "mode") if len(m) >= 50 else np.nan,
                     "mc_mbass": mc_val(m, "mbass") if len(m) >= 50 else np.nan})
    out["annual_mc_in_band"] = pd.DataFrame(rows)
    return out


def figures(ncs, isc, tabs, figdir) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figdir.mkdir(parents=True, exist_ok=True)
    sut = json.load(open(RAW / "himatibetmap" / "repo" / "geojson" / "sutures.geojson"))
    stations = pd.read_csv(PROCESSED / "stations_by_epoch.csv")

    # 1. map of candidate bands
    fig, ax = plt.subplots(figsize=(12, 6.5))
    ax.scatter(ncs["lon"], ncs["lat"], s=1, c="0.75", label="NCS events 1999–2024")
    st = stations.drop_duplicates("code")
    ax.scatter(st["lon"], st["lat"], marker="^", s=16, c="#d94801", ec="k", lw=0.3,
               label="NCS stations (any epoch)")
    for seg in front_segments():
        ax.plot(seg["coords"][:, 0], seg["coords"][:, 1], "k-", lw=1.6)
    ax.plot([], [], "k-", lw=1.6, label="Himalayan front (HimaTibetMap)")
    for f in sut["features"]:
        if f["properties"].get("Name") == "Indus-Yarlung Suture Zone":
            c = np.asarray(f["geometry"]["coordinates"])
            ax.plot(c[:, 0], c[:, 1], "--", c="#6a51a3", lw=1.2)
    ax.plot([], [], "--", c="#6a51a3", label="Indus–Yarlung suture")
    for (s, n), col in zip(BANDS, ["#2171b5", "#238b45", "#cb181d"]):
        p = polygon_lonlat(arc_polygon(s, n))
        ax.plot(p[:, 0], p[:, 1], "-", c=col, lw=1.1, label=f"band −{s}/+{n} km")
    ax.set_xlim(68, 99)
    ax.set_ylim(20, 38)
    ax.set_aspect(1 / np.cos(np.deg2rad(30)))
    ax.legend(fontsize=8, loc="lower left")
    ax.set_title("Candidate study regions: bands around the Himalayan frontal thrust (real data)")
    fig.tight_layout()
    fig.savefig(figdir / "01_candidate_regions.png", dpi=150)
    plt.close(fig)

    # 2. events vs distance from the front
    fig, ax = plt.subplots(figsize=(10, 4))
    bins = np.arange(-400, 701, 25)
    for name, d, col in (("NCS", ncs, "#d94801"), ("ISC", isc, "#2171b5")):
        x = d.loc[~d["beyond_ends"], "dist_front_km"]
        ax.hist(x, bins=bins, histtype="step", lw=1.5, color=col, label=f"{name} (n={len(x)})")
    for v in (-100, -50, 200, 250, 300):
        ax.axvline(v, color="0.5", ls=":", lw=0.8)
    ax.axvline(0, color="k", lw=1)
    ax.set_xlabel("distance from the Himalayan front (km, negative = south / foreland)")
    ax.set_ylabel("events 1999–2024")
    ax.set_title("Where earthquakes are relative to the front (events beyond the arc ends excluded)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(figdir / "02_events_vs_distance_from_front.png", dpi=150)
    plt.close(fig)

    # 3. annual Mc in the -50/+250 band with station counts
    a = tabs["annual_mc_in_band"]
    picks = pd.read_csv(INTERIM / "ndi_picks.csv")
    nst = picks.groupby("year")["sta"].nunique()
    fig, ax = plt.subplots(figsize=(11, 4.5))
    for sec, sty in (("whole arc", "ko-"), ("NW (<81E)", "s--"), ("Nepal (81-88E)", "^--"), ("East (>88E)", "v--")):
        g = a[a["sector"] == sec]
        ax.plot(g["year"], g["mc_mode"], sty, ms=4, label=f"Mc by mode, {sec}")
    ax.set_ylabel("regional Mc (ML+Mc+Mw)")
    ax2 = ax.twinx()
    ax2.bar(nst.index, nst.values, color="#fdae6b", alpha=0.35, label="reporting stations")
    ax2.set_ylabel("NCS stations reporting (sampled)")
    ax.set_zorder(ax2.get_zorder() + 1)
    ax.patch.set_visible(False)
    for b in (2010.5, 2019.5):
        ax.axvline(b, color="0.4", ls=":")
    ax.legend(fontsize=8, loc="upper left")
    ax.set_title("Annual regional Mc in the −50/+250 km band (years with ≥ 50 events), and station counts")
    fig.tight_layout()
    fig.savefig(figdir / "03_annual_mc_and_stations.png", dpi=150)
    plt.close(fig)


def magnitude_scales(ncs: pd.DataFrame, figdir) -> dict[str, pd.DataFrame]:
    """D07 test: NDI ML vs MD (duration/coda) on the same events, and NCS 'MC' = NDI 'MD'?"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    m = pd.read_csv(INTERIM / "ndi_magnitudes.csv")
    m["mag_type"] = m["mag_type"].str.upper()
    w = m.pivot_table(index=["isc_event_id", "year"], columns="mag_type", values="mag", aggfunc="first")
    pairs = w.dropna(subset=["ML", "MD"]).reset_index()
    pairs["diff_md_ml"] = pairs["MD"] - pairs["ML"]
    pairs["ml_bin"] = pd.cut(pairs["ML"], [0, 2.5, 3.0, 3.5, 4.0, 10], right=False)
    by_bin = pairs.groupby("ml_bin", observed=True)["diff_md_ml"].describe().reset_index()
    by_year = pairs.groupby("year")["diff_md_ml"].agg(["size", "mean", "median", "std"]).reset_index()
    combos = (m.groupby("isc_event_id")["mag_type"].apply(lambda s: "+".join(sorted(set(s))))
              .value_counts().rename_axis("ndi_types").reset_index(name="n_events"))

    # NCS 'Mc' magnitudes vs NDI MD at matched time (|dt| <= 5 s, same value expected)
    m["t"] = pd.to_datetime(m["time"], utc=True, errors="coerce")
    md = m[m["mag_type"] == "MD"].dropna(subset=["t"]).sort_values("t")
    nc = ncs[ncs["mag_type"] == "Mc"].copy()
    nc["t"] = pd.to_datetime(nc["origin_time_utc"], utc=True)
    j = pd.merge_asof(nc.sort_values("t"), md[["t", "mag"]].rename(columns={"mag": "ndi_md"}),
                      on="t", direction="nearest", tolerance=pd.Timedelta("5s"))
    j = j.dropna(subset=["ndi_md"])
    ncs_check = pd.DataFrame([{"ncs_Mc_events_in_window": len(nc), "matched_to_NDI_MD": len(j),
                               "identical_value_share": float((j["magnitude"] - j["ndi_md"]).abs().lt(0.05).mean())
                               if len(j) else np.nan}])

    fig, axs = plt.subplots(1, 2, figsize=(11, 4.5))
    axs[0].scatter(pairs["ML"], pairs["MD"], s=4, alpha=0.3)
    lim = [1, 6.5]
    axs[0].plot(lim, lim, "k-", lw=1, label="1:1")
    axs[0].set_xlim(lim)
    axs[0].set_ylim(lim)
    axs[0].set_xlabel("ML (NDI)")
    axs[0].set_ylabel("MD, duration/coda (NDI)")
    axs[0].set_title(f"Same events, both magnitudes (n={len(pairs)})")
    axs[0].legend()
    axs[1].hist(pairs["diff_md_ml"], bins=np.arange(-1.5, 1.55, 0.1), color="#6a51a3")
    axs[1].axvline(pairs["diff_md_ml"].mean(), color="k", ls="--",
                   label=f"mean {pairs['diff_md_ml'].mean():+.2f}, sd {pairs['diff_md_ml'].std():.2f}")
    axs[1].set_xlabel("MD − ML")
    axs[1].legend()
    axs[1].set_title("Difference between the two scales")
    fig.suptitle("Is the NCS duration magnitude on the same scale as ML? (ISC, NDI-reported, real data)")
    fig.tight_layout()
    fig.savefig(figdir / "04_md_vs_ml.png", dpi=150)
    plt.close(fig)
    return {"md_ml_pairs_by_bin": by_bin, "md_ml_pairs_by_year": by_year, "ndi_type_combinations": combos,
            "ncs_mc_equals_ndi_md": ncs_check}


def main() -> None:
    ncs, isc = load_events("ncs"), load_events("isc")
    tabs = tables(ncs, isc)
    if (INTERIM / "ndi_magnitudes.csv").exists():
        (OUT / "figures").mkdir(parents=True, exist_ok=True)
        tabs.update(magnitude_scales(ncs, OUT / "figures"))
    tdir = OUT / "tables"
    tdir.mkdir(parents=True, exist_ok=True)
    for k, v in tabs.items():
        v.to_csv(tdir / f"{k}.csv", index=False)
    figures(ncs, isc, tabs, OUT / "figures")
    write_manifest(OUT, [PROCESSED / "events_ncs.csv", PROCESSED / "events_isc.csv",
                         PROCESSED / "stations_by_epoch.csv", INTERIM / "ndi_picks.csv",
                         INTERIM / "ndi_magnitudes.csv"],
                   {"bands_km": BANDS, "epochs": EPOCHS, "sectors": SECTORS,
                    "front": [s["name"] for s in front_segments()]})
    print(tabs["regional_mc_by_mag_subset"].round(2).to_string())
    print(tabs["annual_mc_in_band"].query("sector == 'whole arc'").round(2).to_string())


if __name__ == "__main__":
    main()
