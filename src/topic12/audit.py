"""Gate B audit of the real catalogues: what is in them, year by year, and how they compare.

Outputs (outputs/audit_catalogs/): tables/*.csv, figures/*.png, manifest.json.
Run:  python -m topic12.audit
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .bmc import dist_km
from .fmd import fmd, mc_val
from .paths import OUTPUTS, PROCESSED
from .provenance import write_manifest

OUT = OUTPUTS / "audit_catalogs"
EXCLUDE = ("bad_time", "pre_1900", "future_time", "bad_coords", "outside_window")
BANDS = [(-np.inf, 3.0, "M<3"), (3.0, 4.0, "3<=M<4"), (4.0, 5.0, "4<=M<5"), (5.0, np.inf, "M>=5")]
# Diagnostic periods for the Phase 2 audit only (they guided D09); the study periods are in config/study.yaml.
EPOCHS = [(1970, 1989), (1990, 1998), (1999, 2010), (2011, 2018), (2019, 2024), (2025, 2026)]


def load(name: str) -> pd.DataFrame:
    d = pd.read_csv(PROCESSED / f"events_{name}.csv", dtype={"qc_flags": str})
    d["qc_flags"] = d["qc_flags"].fillna("")
    d["t"] = pd.to_datetime(d["origin_time_utc"], utc=True, errors="coerce")
    keep = ~d["qc_flags"].str.contains("|".join(EXCLUDE))
    return d[keep & (d["year"] >= 1970)].copy()


def band(m: pd.Series) -> pd.Series:
    out = pd.Series("no magnitude", index=m.index)
    for lo, hi, lab in BANDS:
        out[(m >= lo) & (m < hi)] = lab
    return out


def yearly_tables(d: pd.DataFrame, name: str) -> dict[str, pd.DataFrame]:
    d = d.assign(band=band(d["magnitude"]))
    counts = d.pivot_table(index="year", columns="band", values="event_id", aggfunc="count", fill_value=0)
    counts["total"] = counts.sum(axis=1)
    counts["min_mag"] = d.groupby("year")["magnitude"].min()
    counts["median_mag"] = d.groupby("year")["magnitude"].median()
    types = d.pivot_table(index="year", columns="mag_type", values="event_id", aggfunc="count", fill_value=0)
    agency = d.pivot_table(index="year", columns="preferred_origin_agency", values="event_id",
                           aggfunc="count", fill_value=0)
    return {f"{name}_counts_by_year": counts, f"{name}_magtype_by_year": types,
            f"{name}_origin_agency_by_year": agency}


def epoch_fmd(d: pd.DataFrame, name: str, mag_type: str | None = None) -> pd.DataFrame:
    rows = []
    for a, b in EPOCHS:
        e = d[(d["year"] >= a) & (d["year"] <= b) & d["magnitude"].notna()]
        if mag_type:
            e = e[e["mag_type"] == mag_type]
        m = e["magnitude"].to_numpy()
        row = {"catalog": name, "mag_type": mag_type or "all types (mixed)", "epoch": f"{a}-{b}",
               "n": len(m), "years": b - a + 1}
        if len(m) >= 50:
            row.update(mc_mode=mc_val(m, "mode"), mc_mbass=mc_val(m, "mbass"), mc_gft=mc_val(m, "gft"),
                       min_mag=float(m.min()), max_mag=float(m.max()))
        rows.append(row)
    return pd.DataFrame(rows)


def match(ncs: pd.DataFrame, isc: pd.DataFrame, dt_s: float = 30, dmax_km: float = 50) -> pd.DataFrame:
    """For each event in `isc`, nearest NCS event within dt_s seconds and dmax_km."""
    ncs = ncs.dropna(subset=["t"]).sort_values("t")
    epoch = pd.Timestamp("1970-01-01", tz="UTC")
    # explicit seconds: pandas 3 stores datetimes at variable resolution (e.g. microseconds)
    tn = (ncs["t"] - epoch).dt.total_seconds().to_numpy()
    out = []
    for _, r in isc.dropna(subset=["t"]).iterrows():
        t0 = (r["t"] - epoch).total_seconds()
        i0, i1 = np.searchsorted(tn, [t0 - dt_s, t0 + dt_s])
        best = None
        if i1 > i0:
            c = ncs.iloc[i0:i1]
            dk = dist_km(r["lon"], r["lat"], c["lon"].to_numpy(), c["lat"].to_numpy(), "haversine")
            ok = dk <= dmax_km
            if ok.any():
                j = int(np.argmin(np.where(ok, np.abs(tn[i0:i1] - t0), np.inf)))
                best = (c.iloc[j], dk[j], tn[i0 + j] - t0)
        out.append({
            "isc_event_id": r["event_id"], "year": r["year"], "isc_mag": r["magnitude"],
            "isc_mag_type": r["mag_type"], "isc_origin_agency": r["preferred_origin_agency"],
            "matched": best is not None,
            "ncs_event_id": best[0]["event_id"] if best else None,
            "ncs_mag": best[0]["magnitude"] if best else np.nan,
            "ncs_mag_type": best[0]["mag_type"] if best else None,
            "dt_s": best[2] if best else np.nan, "dist_km": best[1] if best else np.nan,
        })
    return pd.DataFrame(out)


def zones(lat: pd.Series, lon: pd.Series) -> pd.Series:
    """Rough lat/lon zones for the D06 diagnostic only (not the study boundary)."""
    z = np.select([(lat >= 34.5) & (lon < 75.5), (lon >= 92.5) & (lat < 29), (lat >= 31) & (lon >= 79)],
                  ["Hindu Kush/Pamir/N.Pakistan", "NE India/Myanmar", "Tibet"], "Himalayan arc + foreland")
    return pd.Series(z, index=lat.index)


def unmatched_large(mm: pd.DataFrame, ncs: pd.DataFrame, isc: pd.DataFrame) -> pd.DataFrame:
    """Why do some ISC M>=5 events have no NCS match? Nearest NCS event within 10 min.

    Covers the arc zone and the study band: the band reaches into the Hindu Kush/Pamir and NE India
    zones, so selecting by zone alone missed 6 unmatched in-band events.
    """
    from .region import in_study_region

    band = in_study_region(mm["lon"].to_numpy(), mm["lat"].to_numpy())
    a = mm[((mm["zone"] == "Himalayan arc + foreland") | band) & (mm["isc_mag"] >= 5) & ~mm["matched"]]
    u = isc[isc["event_id"].isin(a["isc_event_id"])]
    rows = []
    for _, r in u.iterrows():
        w = ncs[(ncs["t"] - r["t"]).abs() < pd.Timedelta("10min")]
        row = {"isc_event_id": r["event_id"], "t": r["origin_time_utc"], "mag": r["magnitude"],
               "mag_type": r["mag_type"], "agency": r["preferred_origin_agency"], "lat": r["lat"],
               "lon": r["lon"], "dt": np.nan, "dkm": np.nan, "ncs_mag": np.nan}
        if len(w):
            d = dist_km(r["lon"], r["lat"], w["lon"].to_numpy(), w["lat"].to_numpy(), "haversine")
            dt = (w["t"] - r["t"]).dt.total_seconds().to_numpy()
            k = int(np.argmin(np.abs(dt) + d / 10))
            row.update(dt=dt[k], dkm=d[k], ncs_mag=w["magnitude"].to_numpy()[k])
        rows.append(row)
    x = pd.DataFrame(rows)
    x["class"] = np.select(
        [x["dt"].isna(), (x["dt"].abs() <= 30) & (x["dkm"] > 50),
         (x["dt"].abs() > 30) & (x["dt"].abs() <= 120) & (x["dkm"] <= 100)],
        ["no NCS event within 10 min", "same time, >50 km apart", "30-120 s apart, <=100 km"],
        "other nearby NCS event within 10 min")
    x["in_study_band"] = in_study_region(x["lon"].to_numpy(), x["lat"].to_numpy())
    return x


def figures(tabs: dict, ncs: pd.DataFrame, isc: pd.DataFrame, fm: pd.DataFrame, figdir) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figdir.mkdir(parents=True, exist_ok=True)
    labs = [b[2] for b in BANDS]
    colors = ["#9ecae1", "#4292c6", "#08519c", "#08306b"]

    fig, axs = plt.subplots(2, 1, figsize=(11, 7), sharex=True)
    for ax, name in zip(axs, ("ncs", "isc")):
        c = tabs[f"{name}_counts_by_year"].reindex(columns=labs, fill_value=0)
        c.plot.bar(stacked=True, ax=ax, color=colors, width=0.85)
        ax.set_ylabel("events per year")
        ax.set_title(f"{name.upper()} catalogue, download window 24–38°N, 70–98°E (real data)")
        ax.legend(title="magnitude", fontsize=8)
    axs[1].set_xticks(range(0, len(c), 5))
    axs[1].set_xticklabels(c.index[::5])
    fig.tight_layout()
    fig.savefig(figdir / "01_events_per_year_by_magnitude.png", dpi=150)
    plt.close(fig)

    fig, axs = plt.subplots(2, 1, figsize=(11, 7), sharex=True)
    for ax, name in zip(axs, ("ncs", "isc")):
        t = tabs[f"{name}_magtype_by_year"]
        top = t.sum().sort_values(ascending=False).index[:6]
        share = t[top].div(t.sum(axis=1), axis=0)
        share.plot.area(ax=ax, linewidth=0)
        ax.set_ylabel("share of events")
        ax.set_ylim(0, 1)
        ax.set_title(f"{name.upper()}: magnitude type of the published magnitude, by year")
        ax.legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(figdir / "02_magnitude_type_share_by_year.png", dpi=150)
    plt.close(fig)

    t = tabs["isc_origin_agency_by_year"]
    top = t.sum().sort_values(ascending=False).index[:7]
    fig, ax = plt.subplots(figsize=(11, 4))
    t[top].div(t.sum(axis=1), axis=0).plot.area(ax=ax, linewidth=0)
    ax.set_ylim(0, 1)
    ax.set_ylabel("share of events")
    ax.set_title("ISC: agency of the preferred location, by year (NDI = Indian national network)")
    ax.legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(figdir / "03_isc_origin_agency_share.png", dpi=150)
    plt.close(fig)

    fig, axs = plt.subplots(2, 3, figsize=(13, 7), sharey=True)
    for ax, (a, b) in zip(axs.ravel(), EPOCHS):
        for name, d, col in (("NCS", ncs, "#d94801"), ("ISC", isc, "#2171b5")):
            m = d[(d["year"] >= a) & (d["year"] <= b)]["magnitude"].dropna().to_numpy()
            if len(m) < 10:
                continue
            f = fmd(m, 0.1)
            ax.semilogy(f["mi"], f["Ni"], "-", color=col, label=f"{name} cumulative (n={len(m)})")
            ax.semilogy(f["mi"], np.where(f["ni"] > 0, f["ni"], np.nan), "o", ms=2.5, color=col, alpha=0.6)
            row = fm[(fm["catalog"] == name) & (fm["epoch"] == f"{a}-{b}") & (fm["mag_type"].str.startswith("all"))]
            if len(row) and pd.notna(row["mc_mode"].iloc[0]):
                ax.axvline(row["mc_mode"].iloc[0], color=col, ls=":", lw=1)
        ax.set_title(f"{a}–{b}")
        ax.set_xlabel("magnitude (mixed types)")
        ax.legend(fontsize=7)
    axs[0, 0].set_ylabel("number of events")
    fig.suptitle("Regional FMDs per period (dots: per 0.1 bin; lines: cumulative; dotted: Mc by 'mode'). "
                 "Mixed magnitude types — diagnostic only.", fontsize=10)
    fig.tight_layout()
    fig.savefig(figdir / "04_regional_fmd_by_period.png", dpi=150)
    plt.close(fig)


def main() -> None:
    ncs, isc = load("ncs"), load("isc")
    tabs = {}
    tabs.update(yearly_tables(ncs, "ncs"))
    tabs.update(yearly_tables(isc, "isc"))
    fm = pd.concat([epoch_fmd(ncs, "NCS"), epoch_fmd(ncs, "NCS", "ML"),
                    epoch_fmd(isc, "ISC"), epoch_fmd(isc, "ISC", "mb")], ignore_index=True)
    tabs["regional_mc_by_epoch"] = fm

    # NCS vs the Indian-network (NDI) part of ISC, and NCS vs all of ISC, 1990 onward
    ndi = isc[(isc["preferred_origin_agency"] == "NDI") | (isc["magnitude_agency"] == "NDI")]
    m_ndi = match(ncs, ndi)
    m_all = match(ncs, isc[isc["year"] >= 1990])
    tabs["match_isc_ndi_to_ncs"] = m_ndi
    summ = []
    for lab, m in (("ISC events authored by NDI", m_ndi), ("all ISC events (1990+)", m_all)):
        g = m.groupby("year").agg(n=("matched", "size"), matched=("matched", "sum"))
        g["match_rate"] = g["matched"] / g["n"]
        g["set"] = lab
        summ.append(g.reset_index())
    tabs["match_summary_by_year"] = pd.concat(summ, ignore_index=True)
    mm = m_ndi[m_ndi["matched"]]
    tabs["match_mag_diff"] = (mm.assign(diff=mm["ncs_mag"] - mm["isc_mag"])
                              .groupby(["isc_mag_type", "ncs_mag_type"])["diff"]
                              .describe().reset_index())

    # all ISC events 1999-2024 vs NCS, with rough diagnostic zones (D06) and the M>=5 follow-up
    i = isc[(isc["year"] >= 1999) & (isc["year"] <= 2024)]
    mm = match(ncs, i).merge(i[["event_id", "lat", "lon"]], left_on="isc_event_id", right_on="event_id")
    mm["band"] = pd.cut(mm["isc_mag"], [0, 3, 3.5, 4, 4.5, 5, 10], right=False)
    mm["zone"] = zones(mm["lat"], mm["lon"])
    tabs["match_all_isc_1999_2024"] = mm
    tabs["match_rate_by_zone_band"] = mm.pivot_table(index="zone", columns="band", values="matched",
                                                     aggfunc="mean", observed=False)
    tabs["unmatched_arc_M5_check"] = unmatched_large(mm, ncs, isc)

    tdir = OUT / "tables"
    tdir.mkdir(parents=True, exist_ok=True)
    for k, v in tabs.items():
        v.to_csv(tdir / f"{k}.csv")
    figures(tabs, ncs, isc, fm, OUT / "figures")
    write_manifest(OUT, [PROCESSED / "events_ncs.csv", PROCESSED / "events_isc.csv"],
                   {"excluded_flags": list(EXCLUDE), "epochs": EPOCHS, "match": {"dt_s": 30, "dmax_km": 50}})
    print(fm.to_string())
    print(tabs["match_summary_by_year"].groupby("set")[["n", "matched"]].sum())


if __name__ == "__main__":
    main()
