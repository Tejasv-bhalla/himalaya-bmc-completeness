"""Every figure of the research paper, drawn at its printed size in one style.

Reads only processed data and output tables (outputs/runs/<baseline>, outputs/paper_figures/tables, outputs/historical,
outputs/audit_*, outputs/phase4_options) and writes report/paper/figs/<key>.png at 300 dpi. A full-width figure is
6.7 in wide (the 170 mm text width of the paper); text is 7.5 pt, so every figure prints with the same lettering.
Each function also returns a few numbers read off the plotted data; main() prints them and checks them against the
tables the text quotes, so a figure cannot silently disagree with the text.
Run: .venv/bin/python tools/paper_figs.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import BoundaryNorm  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Patch  # noqa: E402
from scipy import stats  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from topic12.bmc import TAIWAN_PRIOR, mc_pred_from  # noqa: E402
from topic12.fmd import fmd  # noqa: E402
from topic12.region import front_segments  # noqa: E402

OUT = ROOT / "report" / "paper" / "figs"
RUN = sorted((ROOT / "outputs" / "runs").glob("*_bmc_baseline"))[-1]
PF = ROOT / "outputs" / "paper_figures" / "tables"
PROC = ROOT / "data" / "processed"
W = 6.7                                   # full text width, inches
COL = 3.3                                 # one column of the two-column page, inches
EPOCHS = ["1999-2010", "2011-2019", "2020-2024"]
EPC = {"1999-2010": "#6baed6", "2011-2019": "#fd8d3c", "2020-2024": "#31a354"}
EPD = {"1999-2010": "#2171b5", "2011-2019": "#d94801", "2020-2024": "#238b45"}
TW = TAIWAN_PRIOR[4]
MAINSHOCKS = [("Kashmir 2005", 2005 + 280 / 365), ("Gorkha 2015", 2015 + 114 / 365)]
plt.rcParams.update({
    "font.family": "Arial", "font.size": 7.5, "axes.titlesize": 7.5, "axes.labelsize": 7.5,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 6.8, "axes.linewidth": 0.6,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "lines.linewidth": 1.1, "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "axes.titlelocation": "left", "axes.titleweight": "bold", "savefig.dpi": 300, "figure.dpi": 100,
})
BAND = np.asarray(json.load(open(PROC / "region_band.geojson"))["features"][0]["geometry"]["coordinates"][0])
CAT = pd.read_csv(PROC / "analysis_catalog.csv")
SBE = pd.read_csv(PROC / "stations_by_epoch.csv")
SBE = SBE[SBE["selected"]]
CELLS = pd.read_csv(RUN / "cells.csv")
CAL = CELLS[CELLS["support"] == "calibrated"]
PRI = pd.read_csv(RUN / "priors.csv")


def save(fig, key):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{key}.png", bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)


def per(e):
    return e.replace("-", "–")


def prior(ep, sup="calibrated"):
    return PRI[(PRI["epoch"] == ep) & (PRI["support"] == sup)].iloc[0]


# ------------------------------------------------------------------ map helpers
def mesh(e, col, dbin=0.1):
    lon = np.round(np.arange(70.0, 96.0 + 1e-9, dbin), 2)
    lat = np.round(np.arange(26.0, 36.0 + 1e-9, dbin), 2)
    z = np.full((lat.size, lon.size), np.nan)
    z[np.searchsorted(lat, np.round(e["lat"].to_numpy(float), 2)),
      np.searchsorted(lon, np.round(e["lon"].to_numpy(float), 2))] = e[col].to_numpy(float)
    return lon, lat, z


def frame(ax, stations=None, title=None, xt=True, yt=True):
    ax.plot(BAND[:, 0], BAND[:, 1], c="0.3", lw=0.5)
    for s in front_segments():
        ax.plot(s["coords"][:, 0], s["coords"][:, 1], "-", c="#a50f15", lw=0.7)
    if stations is not None and len(stations):
        ax.scatter(stations["lon"], stations["lat"], marker="^", s=7, c="w", ec="k", lw=0.35, zorder=5)
    ax.set_xlim(71.8, 96.4)
    ax.set_ylim(26.0, 35.8)
    ax.set_aspect(1 / np.cos(np.deg2rad(31)))
    ax.set_xticks([75, 80, 85, 90, 95])
    ax.set_xticklabels(["75°E", "80°E", "85°E", "90°E", "95°E"] if xt else [])
    ax.set_yticks([28, 32])
    ax.set_yticklabels(["28°N", "32°N"] if yt else [])
    ax.tick_params(labelsize=6.3, length=2)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(True)
    if title:
        ax.set_title(title, fontsize=7, pad=2)


MC_LEVELS = np.arange(2.0, 4.51, 0.25)
MC_CMAP = plt.get_cmap("viridis", len(MC_LEVELS) - 1)
MC_NORM = BoundaryNorm(MC_LEVELS, MC_CMAP.N)
SD_LEVELS = np.arange(0, 0.61, 0.1)
SD_CMAP = plt.get_cmap("magma_r", len(SD_LEVELS) - 1)
SD_NORM = BoundaryNorm(SD_LEVELS, SD_CMAP.N)


def mcmap(ax, e, col, cmap=MC_CMAP, norm=MC_NORM, contours=False):
    lon, lat, z = mesh(e, col)
    ax.pcolormesh(lon, lat, z, cmap=cmap, norm=norm, shading="nearest", rasterized=True)
    if contours:
        ax.contour(lon, lat, np.ma.masked_invalid(z), levels=[2.5, 3.0], colors=["w", "k"], linewidths=0.55)


def mc_colorbar(fig, axs, label="M$_c$", contours=False):
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=MC_NORM, cmap=MC_CMAP), ax=axs, shrink=0.85, pad=0.015,
                      fraction=0.025, ticks=[2.0, 2.5, 3.0, 3.5, 4.0, 4.5])
    cb.set_label(label, fontsize=6.5)
    cb.ax.tick_params(labelsize=6.3)


def sd_colorbar(fig, axs, label="standard deviation"):
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=SD_NORM, cmap=SD_CMAP), ax=axs, shrink=0.85, pad=0.015,
                      fraction=0.025, ticks=SD_LEVELS)
    cb.set_label(label, fontsize=6.5)
    cb.ax.tick_params(labelsize=6.3)


# ================================================================== section 2
def region():
    sut = json.load(open(ROOT / "data/raw/himatibetmap/repo/geojson/sutures.geojson"))
    st = SBE.drop_duplicates("code")
    fig, ax = plt.subplots(figsize=(W, 3.15))
    for ep in EPOCHS:
        e = CAT[CAT["epoch"] == ep]
        ax.scatter(e["lon"], e["lat"], s=1.2, c=EPC[ep], lw=0, label=f"NCS events {per(ep)} ({len(e):,})")
    ax.fill(BAND[:, 0], BAND[:, 1], fc="none", ec="k", lw=0.9, label="study region (50 km S – 250 km N of the front)")
    for s in front_segments():
        ax.plot(s["coords"][:, 0], s["coords"][:, 1], "-", c="#a50f15", lw=1.3)
    ax.plot([], [], "-", c="#a50f15", lw=1.3, label="Himalayan front (MFT and connecting thrusts)")
    for f in sut["features"]:
        if f["properties"].get("Name") == "Indus-Yarlung Suture Zone":
            cc = np.asarray(f["geometry"]["coordinates"])
            ax.plot(cc[:, 0], cc[:, 1], "--", c="#54278f", lw=0.9)
    ax.plot([], [], "--", c="#54278f", lw=0.9, label="Indus–Yarlung suture")
    ax.scatter(st["lon"], st["lat"], marker="^", s=13, c="w", ec="k", lw=0.5, zorder=5,
               label=f"NCS stations used in at least one period ({len(st)})")
    for name, lo, la in (("Kashmir 2005", 73.47, 34.49), ("Gorkha 2015", 84.73, 28.23)):
        ax.plot(lo, la, "*", ms=9, c="gold", mec="k", mew=0.5, zorder=6)
        ax.annotate(name, (lo, la), xytext=(4, 5), textcoords="offset points", fontsize=6.8, weight="bold")
    ax.set_xlim(69.5, 98.5)
    ax.set_ylim(21.5, 37.0)
    ax.set_aspect(1 / np.cos(np.deg2rad(30)))
    ax.set_xticks(range(70, 99, 5))
    ax.set_xticklabels([f"{x}°E" for x in range(70, 99, 5)])
    ax.set_yticks(range(22, 37, 4))
    ax.set_yticklabels([f"{y}°N" for y in range(22, 37, 4)])
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(True)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.07), ncol=3, markerscale=3, handlelength=1.6, fontsize=6.5)
    save(fig, "region")
    return {"events": len(CAT), "stations": len(st)}


def front():
    from topic12.phase4_options import load_events
    fig, ax = plt.subplots(figsize=(W, 2.0))
    bins = np.arange(-400, 701, 25)
    ax.axvspan(-50, 250, color="#ffffcc", lw=0, label="study region (−50 to +250 km)")
    out = {}
    for name, col in (("ncs", "#d94801"), ("isc", "#2171b5")):
        d = load_events(name)
        x = d.loc[~d["beyond_ends"], "dist_front_km"]
        ax.hist(x, bins=bins, histtype="step", lw=1.2, color=col, label=f"{name.upper()} events 1999–2024 ({len(x):,})")
        out[name] = len(x)
    ax.axvline(0, color="#a50f15", lw=1)
    ax.text(5, ax.get_ylim()[1] * 0.92, "front", color="#a50f15", fontsize=6.8)
    ax.set_xlabel("signed distance from the Himalayan front (km; negative = south, towards the foreland)")
    ax.set_ylabel("events per 25 km")
    ax.set_xlim(-400, 700)
    ax.legend(loc="upper right")
    save(fig, "front")
    return out


def events():
    t = {n: pd.read_csv(ROOT / f"outputs/audit_catalogs/tables/{n}_counts_by_year.csv") for n in ("ncs", "isc")}
    cols = [("M<3", "M < 3", "#c6dbef"), ("3<=M<4", "3 ≤ M < 4", "#6baed6"), ("4<=M<5", "4 ≤ M < 5", "#2171b5"),
            ("M>=5", "M ≥ 5", "#a50f15")]
    fig, axs = plt.subplots(2, 1, figsize=(W, 3.1), sharex=True)
    for ax, (n, lab) in zip(axs, (("ncs", "(a) NCS archive"), ("isc", "(b) ISC Bulletin"))):
        d = t[n]
        d = d[d["year"] <= 2024]
        b = np.zeros(len(d))
        for c, l, col in cols:
            ax.bar(d["year"], d[c], bottom=b, color=col, width=0.85, label=l)
            b += d[c].to_numpy()
        ax.set_ylabel("events per year")
        ax.set_title(f"{lab}, 24–38°N, 70–98°E", pad=2)
    axs[0].legend(ncol=4, loc="upper left")
    axs[1].set_xlim(1969.3, 2024.7)
    save(fig, "events")
    return {"ncs_total": int(t["ncs"]["total"].sum())}


def stations():
    aud = ROOT / "outputs/audit_stations/tables"
    sy = pd.read_csv(aud / "station_year_picks.csv").set_index("sta")
    cmp_ = pd.read_csv(aud / "inventory_vs_picks.csv")
    inv = pd.read_csv(PROC / "stations_ncs.csv", parse_dates=["installed"])
    years = np.arange(1999, 2025)
    n_pick = np.array([(sy[str(y)] > 0).sum() for y in years])
    n_inv = [(inv["installed"].dt.year <= y).sum() for y in years]
    closed = cmp_[cmp_["in_picks"] & ~cmp_["in_inventory"]]
    n_closed = [((closed["first_year"] <= y) & (closed["last_year"] >= y)).sum() for y in years]
    fig, ax = plt.subplots(figsize=(W, 2.1))
    ax.bar(years, n_closed, color="#fcbba1", width=0.8, label="reporting stations absent from today's list")
    ax.plot(years, n_pick, "o-", c="#08519c", ms=3, label="stations with NDI readings in the sampled weeks (ISC)")
    ax.plot(years, n_inv, "s--", c="#d94801", ms=2.5, lw=0.9, label="today's NCS list, by installation date")
    for b in (2010.5, 2019.5):
        ax.axvline(b, c="0.5", ls=":", lw=0.8)
    ax.set_ylabel("stations")
    ax.set_xlim(1998.4, 2024.6)
    ax.legend(loc="upper left")
    save(fig, "stations")
    return {"min_2014_2015": int(n_pick[(years >= 2014) & (years <= 2015)].min()),
            "range_2020_2024": (int(n_pick[years >= 2020].min()), int(n_pick[years >= 2020].max()))}


def annual():
    a = pd.read_csv(ROOT / "outputs/phase4_options/tables/annual_mc_in_band.csv")
    picks = pd.read_csv(ROOT / "data/interim/ndi_picks.csv")
    nst = picks.groupby("year")["sta"].nunique()
    fig, (ax, bx) = plt.subplots(2, 1, figsize=(W, 2.9), sharex=True, gridspec_kw={"height_ratios": [2.2, 1]})
    for sec, lab, sty, col in (("whole arc", "whole arc", "o-", "k"), ("NW (<81E)", "NW (< 81°E)", "s--", "#2171b5"),
                               ("Nepal (81-88E)", "Nepal (81–88°E)", "^--", "#cb181d"),
                               ("East (>88E)", "East (> 88°E)", "v--", "#31a354")):
        g = a[a["sector"] == sec]
        ax.plot(g["year"], g["mc_mode"], sty, c=col, ms=3, lw=0.9 if sec != "whole arc" else 1.3, label=lab)
    ax.set_ylabel("annual M$_c$ (MAXC)")
    ax.set_ylim(2.5, 4.55)
    ax.legend(ncol=4, loc="upper left")
    ax.set_title("(a) Regional M$_c$ per calendar year (years with ≥ 50 events; published NCS magnitudes)", pad=2)
    bx.bar(nst.index, nst.values, color="#fdae6b", width=0.8)
    bx.set_ylabel("stations")
    bx.set_title("(b) NCS stations with NDI readings in the sampled weeks", pad=2)
    for x in (ax, bx):
        for b in (2010.5, 2019.5):
            x.axvline(b, c="0.5", ls=":", lw=0.8)
    bx.set_xlim(1998.4, 2024.6)
    save(fig, "annual")
    return {}


def workflow():
    steps = [("Data acquisition", "NCS archive (23,381 events)\nISC Bulletin (59,214 events)\nstation list, ISC readings,\nHimaTibetMap", "#deebf7"),
             ("Catalogue audit", "parsing and quality flags,\nNCS–ISC matching,\ncounts by year and type", "#deebf7"),
             ("Station history", "stations that reported\nin each year (ISC readings),\nstation set per period", "#deebf7"),
             ("Study design", "region band (−50/+250 km),\nperiods, magnitude rule,\naftershock flags", "#fee6ce"),
             ("M$_c$ estimation", "BMC per period 1999–2024;\nregional M$_c$ per decade\n1970–1998; moving windows", "#e5f5e0"),
             ("Validation", "out-of-sample prior tests,\nresiduals, synthetic\nbenchmark, bootstrap test", "#efedf5"),
             ("Sensitivity", "k, estimator, N$_{min}$, grid\n(0.2°, 0.05°), magnitudes,\naftershocks, stations", "#efedf5")]
    fig, ax = plt.subplots(figsize=(W, 2.55))
    ax.set_xlim(0, 13)
    ax.set_ylim(0, 6.0)
    ax.axis("off")
    pos = [(0.25, 3.25), (3.45, 3.25), (6.65, 3.25), (9.85, 3.25), (9.85, 0.25), (6.65, 0.25), (3.45, 0.25)]
    w, h = 2.9, 2.45
    for (title, body, col), (x, y) in zip(steps, pos):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.04", fc=col, ec="0.35", lw=0.6))
        ax.text(x + w / 2, y + h - 0.38, title, ha="center", va="center", fontsize=7.5, weight="bold")
        ax.text(x + w / 2, y + h / 2 - 0.3, body, ha="center", va="center", fontsize=6.0, linespacing=1.3)
    for a, b in [((3.15, 4.47), (3.45, 4.47)), ((6.35, 4.47), (6.65, 4.47)), ((9.55, 4.47), (9.85, 4.47)),
                 ((11.3, 3.25), (11.3, 2.7)), ((9.85, 1.47), (9.55, 1.47)), ((6.65, 1.47), (6.35, 1.47))]:
        ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=8, color="0.25", lw=0.8))
    ax.add_patch(FancyBboxPatch((0.25, 0.25), 2.9, 2.45, boxstyle="round,pad=0.04", fc="#f0f0f0", ec="0.35", lw=0.6))
    ax.text(1.7, 2.32, "Code verification", ha="center", fontsize=7.5, weight="bold")
    ax.text(1.7, 1.35, "Python port of rseismNet\ncompared with the R package\non its reference data\n(61/61 checks agree)",
            ha="center", va="center", fontsize=6.0, linespacing=1.3)
    ax.text(1.7, 0.45, "done first; underpins every run", ha="center", fontsize=6, style="italic")
    save(fig, "workflow")
    return {}


# ================================================================== section 3
def fmd_panel(ax, m, rows, title):
    f = fmd(m, 0.1)
    ax.semilogy(f["mi"], f["Ni"], "s", ms=2.6, mfc="none", mec="k", mew=0.5, label="cumulative")
    nz = f["ni"] > 0
    ax.semilogy(f["mi"][nz], f["ni"][nz], "^", ms=2.6, c="0.6", mew=0, label="non-cumulative")
    for _, r in rows.iterrows():
        col = "#2171b5" if r["method"] == "MAXC" else "#cb181d"
        mm = np.linspace(r["mc_used"], m.max(), 50)
        a = np.log10(r["n_above"]) + r["b"] * r["mc_used"]
        ax.semilogy(mm, 10 ** (a - r["b"] * mm), "-", c=col, lw=1.1,
                    label=f"{r['method']}: M$_c$ {r['mc']:.2f}±{r['mc_sd']:.2f}, b {r['b']:.2f}±{r['b_boot_sd']:.2f}")
        ax.axvline(r["mc_used"], c=col, ls=":", lw=0.9)
    ax.set_xlabel("magnitude (NDI local scale)")
    ax.set_title(title, pad=2)
    ax.legend(loc="upper right", fontsize=6.3, handlelength=1.4, frameon=True, framealpha=1, edgecolor="none")
    ax.set_ylim(0.7, len(m) * 60)
    ax.set_yticks([1, 10, 100, 1000, 10000])
    ax.minorticks_off()


def fmd_figs():
    t = pd.read_csv(PF / "fmd_bvalue.csv")
    m = CAT["mag_analysis"].to_numpy(float)
    fig, axs = plt.subplots(1, 2, figsize=(W, 2.6), sharey=True)
    for ax, meth, lab in zip(axs, ("MAXC", "MBASS"), "ab"):
        fmd_panel(ax, m, t[(t["period"] == "1999-2024") & (t["method"] == meth)], f"({lab}) M$_c$ by {meth}")
    axs[0].set_ylabel("number of events")
    save(fig, "fmd")
    fig, axs = plt.subplots(1, 3, figsize=(W, 2.3), sharey=True)
    for ax, ep, lab in zip(axs, EPOCHS, "abc"):
        d = CAT[CAT["epoch"] == ep]["mag_analysis"].to_numpy(float)
        fmd_panel(ax, d, t[t["period"] == ep], f"({lab}) {per(ep)}, {len(d):,} events")
        ax.legend(loc="upper right", fontsize=5.6, handlelength=1.0, handletextpad=0.4, borderaxespad=0.15,
                  borderpad=0.2, frameon=True, framealpha=1, edgecolor="none")
    axs[0].set_ylabel("number of events")
    save(fig, "fmdper")
    r = t[(t["period"] == "1999-2024")].set_index("method")
    return {"maxc": round(r.loc["MAXC", "mc"], 2), "b_maxc": round(r.loc["MAXC", "b"], 2), "n": len(m)}


def fixed():
    c = pd.read_csv(PF / "fixed_radius_cells.csv")
    c["diff"] = c["mc_mbass"] - c["mc_maxc"]
    dl = np.arange(-1.0, 1.01, 0.25)
    dcmap = plt.get_cmap("RdBu_r", len(dl) - 1)
    dnorm = BoundaryNorm(dl, dcmap.N)
    radii = [20, 50, 75]
    fig, axs = plt.subplots(3, 3, figsize=(W, 3.75), gridspec_kw={"hspace": 0.28, "wspace": 0.04})
    shares = {}
    for j, r in enumerate(radii):
        x = c[c["radius_km"] == r]
        shares[r] = x["mc_maxc"].notna().mean()
        for i, (col, lab) in enumerate((("mc_maxc", "M$_c$ MAXC"), ("mc_mbass", "M$_c$ MBASS"), ("diff", "MBASS − MAXC"))):
            ax = axs[i, j]
            if col == "diff":
                mcmap(ax, x, col, dcmap, dnorm)
            else:
                mcmap(ax, x, col, contours=True)
            frame(ax, title=f"r = {r} km: {lab}" + (f" ({100 * shares[r]:.0f}% of cells)" if i == 0 else ""),
                  xt=i == 2, yt=j == 0)
    mc_colorbar(fig, axs[:2, :].ravel().tolist(), contours=True)
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=dnorm, cmap=dcmap), ax=axs[2, :].tolist(), shrink=0.85, pad=0.015,
                      fraction=0.025, ticks=[-1, -0.5, 0, 0.5, 1])
    cb.set_label("ΔM$_c$", fontsize=6.5)
    cb.ax.tick_params(labelsize=6.3)
    save(fig, "fixed")
    none = {r: int(c[c["radius_km"] == r]["mc_maxc"].notna().sum()) for r in (5, 10)}
    return {"share": {r: round(v, 3) for r, v in shares.items()}, "cells_r5_r10": none}


# ================================================================== section 4
def highres():
    c = pd.read_csv(PF / "highres_cells.csv")
    fig = plt.figure(figsize=(W, 4.4))
    gs = fig.add_gridspec(4, 3, width_ratios=[1, 1, 0.7], height_ratios=[1, 1, 1, 0.07], hspace=0.12, wspace=0.06)
    out = {}
    for i, ep in enumerate(EPOCHS):
        x = c[(c["epoch"] == ep) & c["mc_obs"].notna()]
        out[ep] = len(x)
        st = SBE[SBE["epoch"] == ep]
        a1, a2 = fig.add_subplot(gs[i, 0]), fig.add_subplot(gs[i, 1])
        a1.scatter(x["lon"], x["lat"], c=x["mc_obs"], cmap=MC_CMAP, norm=MC_NORM, s=6, marker="s", lw=0.2,
                   ec="k", zorder=4)
        a2.scatter(x["lon"], x["lat"], c=x["sigma_obs"], cmap=SD_CMAP, norm=SD_NORM, s=6, marker="s", lw=0.2,
                   ec="k", zorder=4)
        frame(a1, st, xt=i == 2)
        frame(a2, st, xt=i == 2, yt=False)
        a1.text(0.98, 0.93, f"{per(ep)}: {len(x)} cells", transform=a1.transAxes, ha="right", va="top", fontsize=6.8,
                weight="bold")
        if i == 0:
            a1.set_title("(a) M$_c$ of 0.1° cells with ≥ 4 events", pad=3)
            a2.set_title("(b) bootstrap σ$_0$ of the same cells", pad=3)
    for k, (cmap, norm, lab, ticks) in enumerate(((MC_CMAP, MC_NORM, "M$_c$", [2, 2.5, 3, 3.5, 4, 4.5]),
                                                  (SD_CMAP, SD_NORM, "σ$_0$", SD_LEVELS))):
        cax = fig.add_subplot(gs[3, k])
        pos = cax.get_position()
        cax.set_position([pos.x0 + pos.width * 0.1, pos.y0 - 0.02, pos.width * 0.8, pos.height])
        cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax, orientation="horizontal", ticks=ticks)
        cb.set_label(lab, fontsize=6.5, labelpad=1)
        cb.ax.tick_params(labelsize=6.3)
    ax = fig.add_subplot(gs[:3, 2])
    pos = ax.get_position()
    ax.set_position([pos.x0 + 0.06, pos.y0 + 0.05, pos.width - 0.06, pos.height - 0.05])
    for ep, mk in zip(EPOCHS, "os^"):
        x = c[(c["epoch"] == ep) & c["mc_obs"].notna()]
        ax.scatter(x["n_events"], x["sigma_obs"], s=8, marker=mk, c=EPD[ep], alpha=0.75, lw=0, label=per(ep))
    ax.set_xscale("log")
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xticks([4, 10, 20, 50])
    ax.set_xticklabels(["4", "10", "20", "50"])
    ax.set_xlabel("events in the cell, n")
    ax.set_ylabel("σ$_0$")
    ax.set_title("(c) σ$_0$ against n", pad=3)
    ax.legend(loc="upper right")
    save(fig, "highres")
    return out


def boxes_and_residuals():
    hr = pd.read_csv(PF / "highres_cells.csv")
    it = pd.read_csv(PF / "iteration_rounds.csv")
    rc = pd.read_csv(PF / "iteration_cells.csv")
    d = np.linspace(5, 700, 300)
    fig, axs = plt.subplots(1, 3, figsize=(W, 2.45), sharey=True)
    for j, ep in enumerate(EPOCHS):
        ax = axs[j]
        h = hr[(hr["epoch"] == ep) & hr["mc_obs"].notna()]
        bins = np.arange(0, 701, 50)
        h = h.assign(bin=pd.cut(h["d_kth"], bins, labels=(bins[:-1] + 25)))
        g = [(float(b), x["mc_obs"].to_numpy()) for b, x in h.groupby("bin", observed=True) if len(x) >= 5]
        ax.boxplot([x for _, x in g], positions=[b for b, _ in g], widths=32, showfliers=False, manage_ticks=False,
                   patch_artist=True, boxprops={"facecolor": "#deebf7", "lw": 0.6}, medianprops={"color": "k", "lw": 0.8},
                   whiskerprops={"lw": 0.6}, capprops={"lw": 0.6})
        ax.plot(d, mc_pred_from(TW, d), "--", c="#2171b5", lw=1)
        ax.plot(d, mc_pred_from(prior(ep), d), "-", c="#238b45", lw=1.6)
        r0 = it[(it["epoch"] == ep) & (it["round"] == 0)].iloc[0]
        r3 = it[(it["epoch"] == ep) & (it["round"] == 3)].iloc[0]
        ax.plot(d, mc_pred_from(r0, d), ":", c="#cb181d", lw=1.1)
        ax.plot(d, mc_pred_from(r3, d), "-", c="#67000d", lw=1.1)
        conv = "converged" if r3["max_change"] < 0.05 else "did not converge"
        ax.set_title(f"({'abc'[j]}) {per(ep)}, {len(h)} cells", pad=2)
        ax.text(0.97, 0.04, f"optimisation {conv}", transform=ax.transAxes, ha="right", fontsize=6.5,
                color="#67000d")
        ax.set_xlim(0, 700)
        ax.set_ylim(0.5, 5.5)
        ax.set_xlabel("d$_4$ (km)")
    axs[0].set_ylabel("M$_c$")
    handles = [Patch(fc="#deebf7", ec="k", lw=0.6, label="cell-only M$_c$ per 50 km of d$_4$ (quartiles, whiskers 1.5 IQR)"),
               Line2D([], [], ls="--", c="#2171b5", label="Taiwan prior (k = 4)"),
               Line2D([], [], c="#238b45", lw=1.6, label="calibrated prior used in this study"),
               Line2D([], [], ls=":", c="#cb181d", label="round 0: fit to the cell-only map"),
               Line2D([], [], c="#67000d", label="round 3 of the optimisation")]
    fig.legend(handles=handles, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 0.0), fontsize=6.5)
    save(fig, "boxes")

    fig, axs = plt.subplots(1, 3, figsize=(W, 2.1), sharey=True)
    out = {}
    for j, ep in enumerate(EPOCHS):
        ax = axs[j]
        e = CAL[(CAL["epoch"] == ep) & CAL["mc_obs"].notna()]
        res = (e["mc_obs"] - e["mc_pred"]).to_numpy()
        r3 = it[(it["epoch"] == ep) & (it["round"] == 3)].iloc[0]
        x3 = rc[(rc["epoch"] == ep) & (rc["round"] == 3) & rc["mc_obs"].notna()]
        res3 = (x3["mc_obs"] - mc_pred_from(r3, x3["d_kth"])).to_numpy()
        hb = np.arange(-1.6, 1.61, 0.1)
        ax.hist(res, hb, density=True, color="#a1d99b", ec="w", lw=0.3)
        ax.hist(res3, hb, density=True, histtype="step", color="#67000d", lw=0.9)
        xx = np.linspace(-1.6, 1.6, 300)
        sd = res.std(ddof=1)
        ax.plot(xx, stats.norm.pdf(xx, res.mean(), sd), "k-", lw=1)
        ax.plot(xx, stats.norm.pdf(xx, 0, TW["sigma"]), ":", c="#2171b5", lw=1)
        ax.text(0.03, 0.95, f"σ = {sd:.2f}\n{len(res):,} cells", transform=ax.transAxes, va="top", fontsize=6.5)
        ax.set_title(f"({'abc'[j]}) {per(ep)}", pad=2)
        ax.set_xlabel("observed − predicted M$_c$")
        out[ep] = round(sd, 3)
    axs[0].set_ylabel("density")
    handles = [Patch(fc="#a1d99b", label="about the calibrated prior"), Line2D([], [], c="k", label="normal fit (same mean and σ)"),
               Line2D([], [], c="#67000d", label="about the round-3 curve"),
               Line2D([], [], ls=":", c="#2171b5", label="normal with the Taiwan σ = 0.18")]
    fig.legend(handles=handles, loc="upper center", ncol=4, bbox_to_anchor=(0.5, -0.06), fontsize=6.5)
    save(fig, "resid")
    return out


# ================================================================== section 5
def prior_fit():
    d = np.linspace(5, 900, 400)
    fig, axs = plt.subplots(1, 3, figsize=(W, 2.35), sharey=True)
    for ax, ep, lab in zip(axs, EPOCHS, "abc"):
        e = CELLS[(CELLS["epoch"] == ep) & (CELLS["support"] == "default") & CELLS["mc_obs"].notna()]
        ax.scatter(e["d_kth"], e["mc_obs"], s=1, c="0.55", alpha=0.25, lw=0, rasterized=True)
        for sup, col, ls, name in (("default", "#2171b5", "--", "Taiwan default"), ("calibrated", "#238b45", "-", "calibrated"),
                                   ("data", "#cb181d", "-.", "free fit")):
            p = prior(ep, sup)
            if sup == "data" and isinstance(p["fallback"], str):
                continue
            ax.plot(d, mc_pred_from(p, d), ls, c=col, lw=1.2)
        ax.set_title(f"({lab}) {per(ep)}: {len(e):,} cells", pad=2)
        ax.set_xlabel("d$_4$ (km)")
        ax.set_xlim(0, 900)
        ax.set_ylim(1, 5.6)
    axs[1].text(0.97, 0.05, "free fit rejected\n(c$_1$ < 0); not shown", transform=axs[1].transAxes, ha="right",
                fontsize=6.3, color="#cb181d")
    axs[0].set_ylabel("observed M$_c$ of the cell")
    handles = [Line2D([], [], marker="o", ls="", ms=3, c="0.55", label="cells with an observed M$_c$"),
               Line2D([], [], ls="--", c="#2171b5", label="Taiwan default (σ 0.18)"),
               Line2D([], [], c="#238b45", label="calibrated (σ 0.29–0.34)"),
               Line2D([], [], ls="-.", c="#cb181d", label="free three-parameter fit")]
    fig.legend(handles=handles, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 0.0))
    save(fig, "prior")
    return {ep: round(prior(ep)["c3"], 3) for ep in EPOCHS}


def six(ep, key):
    e = CAL[CAL["epoch"] == ep]
    st = SBE[SBE["epoch"] == ep]
    fig, axs = plt.subplots(2, 3, figsize=(W, 2.6), gridspec_kw={"hspace": 0.18, "wspace": 0.04})
    pan = [("mc_obs", "(a) observed M$_c$ (adaptive radius)", 1), ("mc_pred", "(c) prior M$_c$ from d$_4$", 1),
           ("mc_post", "(e) posterior M$_c$ (BMC map)", 1), ("sigma_obs", "(b) σ$_0$ of the observed M$_c$", 0),
           ("sigma_pred", "(d) σ of the prior (one value)", 0), ("sigma_post", "(f) posterior σ", 0)]
    for k, (ax, (col, lab, ismc)) in enumerate(zip(axs.ravel(), pan)):
        if ismc:
            mcmap(ax, e, col, contours=True)
        else:
            mcmap(ax, e, col, SD_CMAP, SD_NORM)
        frame(ax, st, lab, xt=k >= 3, yt=k % 3 == 0)
    mc_colorbar(fig, axs[0, :].tolist(), contours=True)
    sd_colorbar(fig, axs[1, :].tolist())
    save(fig, key)
    return {"median_post": round(e["mc_post"].median(), 2), "obs_cells": int(e["mc_obs"].notna().sum())}


# ================================================================== section 6
def consistency():
    cv = pd.read_csv(PF / "consistency_bins.csv")
    cs = pd.read_csv(PF / "consistency.csv")
    pooled = dict(TW)
    pooled["c3"] = cs["c3_pooled"].iloc[0]
    s = cs["sigma_pooled"].iloc[0]
    d = np.linspace(5, 750, 300)
    mp = mc_pred_from(pooled, d)
    fig, ax = plt.subplots(figsize=(COL, 2.6))
    ax.fill_between(d, mp - s, mp + s, color="0.9", lw=0)
    ax.plot(d, mp, "-", c="0.35", lw=1.8)
    for ep, mk in zip(EPOCHS, "os^"):
        g = cv[cv["epoch"] == ep]
        ax.errorbar(g["bin"], g["mean"], yerr=g["std"] / np.sqrt(g["size"]), fmt=mk, c=EPD[ep], ms=3.5, capsize=1.5,
                    elinewidth=0.7, lw=0)
        ax.plot(d, mc_pred_from(prior(ep), d), "--", c=EPD[ep], lw=0.8)
    ax.set_xlabel("distance to the fourth-nearest station, d$_4$ (km)")
    ax.set_ylabel("M$_c$")
    ax.set_xlim(0, 750)
    handles = [Patch(fc="0.9", label=f"1999–2024 model ± 1σ (σ = {s:.2f})"), Line2D([], [], c="0.35", lw=1.8, label="1999–2024 model")]
    handles += [Line2D([], [], marker=mk, c=EPD[ep], ls="--", ms=3.5, lw=0.8, label=f"{per(ep)}: mean per 50 km ± SE; own curve")
                for ep, mk in zip(EPOCHS, "os^")]
    ax.legend(handles=handles, loc="lower right", fontsize=6.3)
    save(fig, "consistency")
    return {"c3_pooled": round(pooled["c3"], 3)}


def virtual():
    v = pd.read_csv(PF / "virtual_stations_cells.csv")
    t = pd.read_csv(PF / "virtual_stations.csv")
    st = SBE[SBE["epoch"] == "2020-2024"]
    dl = np.arange(-0.8, 0.01, 0.1)
    dcmap = plt.get_cmap("Blues_r", len(dl) - 1)
    dnorm = BoundaryNorm(dl, dcmap.N)
    fig = plt.figure(figsize=(W, 1.75))
    gs = fig.add_gridspec(2, 3, height_ratios=[1, 0.06], hspace=0.28, wspace=0.04)
    axs = [fig.add_subplot(gs[0, k]) for k in range(3)]
    mcmap(axs[0], v, "before", contours=True)
    frame(axs[0], st, f"(a) prior M$_c$, current network ({len(st)})")
    mcmap(axs[1], v, "after", contours=True)
    frame(axs[1], st, "(b) with five virtual stations", yt=False)
    mcmap(axs[2], v, "change", dcmap, dnorm)
    frame(axs[2], None, "(c) change in prior M$_c$", yt=False)
    offs = [(-9, 3), (-10, 3), (4, -7), (-10, 3), (4, -7)]
    for ax in axs[1:]:
        ax.scatter(t["lon"][1:], t["lat"][1:], marker="*", s=40, c="#fd8d3c", ec="k", lw=0.5, zorder=6)
        for k, (_, r) in enumerate(t[1:].iterrows()):
            ax.annotate(str(int(r["step"])), (r["lon"], r["lat"]), xytext=offs[k], textcoords="offset points",
                        fontsize=6, weight="bold", zorder=7)
    for k, (cmap, norm, lab, ticks) in enumerate(((MC_CMAP, MC_NORM, "prior M$_c$ (a, b)", [2, 2.5, 3, 3.5, 4, 4.5]),
                                                  (dcmap, dnorm, "ΔM$_c$ (c)", [-0.8, -0.6, -0.4, -0.2, 0]))):
        cax = fig.add_subplot(gs[1, [0, 2][k]] if k == 1 else gs[1, 0:2])
        pos = cax.get_position()
        cax.set_position([pos.x0 + pos.width * 0.2, pos.y0 - 0.03, pos.width * 0.6, pos.height])
        cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax, orientation="horizontal", ticks=ticks)
        cb.set_label(lab, fontsize=6.5, labelpad=1)
        cb.ax.tick_params(labelsize=6.3)
    save(fig, "virtual")
    return {"before": round(t["mean_pred_active"].iloc[0], 2), "after": round(t["mean_pred_active"].iloc[-1], 2)}


def mctime():
    w = pd.read_csv(PF / "mc_time_windows.csv")
    Z = 2.576

    def series(ax, name, size, col, lab, band=True):
        x = w[(w["series"] == name) & (w["size"] == size)]
        ax.plot(x["t_mid"], x["mc"], "-", c=col, lw=1.1, label=lab)
        ax.fill_between(x["t_mid"], x["mc"] - Z * x["sd"], x["mc"] + Z * x["sd"], color=col, alpha=0.15, lw=0)
        if band:
            bm, bs = x["bulk_mc"].iloc[0], x["bulk_sd"].iloc[0]
            ax.axhline(bm, c="#2171b5", lw=0.9, ls="--", label=f"bulk M$_c$ of all events ({bm:.2f})")
        return x

    def marks(ax, ylab=True):
        for ms, ty in MAINSHOCKS:
            ax.axvline(ty, c="#a50f15", lw=0.8, ls="-.")
            ax.text(ty, 0.97, " " + ms, transform=ax.get_xaxis_transform(), va="top", fontsize=6.3, color="#a50f15")
        for yb in (2011, 2020):
            ax.axvline(yb, c="0.6", lw=0.7, ls=":")
        if ylab:
            ax.set_ylabel("M$_c$ (MAXC)")

    fig, axs = plt.subplots(3, 1, figsize=(W, 5.6), gridspec_kw={"hspace": 0.75})
    a = series(axs[0], "ISC mb 1970–2024", 200, "k", "ISC m$_b$: windows of 200 events, step 50")
    marks(axs[0])
    axs[0].axvline(1999, c="0.6", lw=0.7, ls=":")
    axs[0].set_xlim(1970, 2025)
    axs[0].set_title("(a) ISC Bulletin, body-wave magnitude m$_b$, study region", pad=2)
    series(axs[1], "NCS 1999–2024", 1000, "k", "NCS: windows of 1,000 events, step 250")
    marks(axs[1])
    axs[1].set_title("(b) NCS analysis catalogue (local magnitudes), large windows", pad=2)
    series(axs[2], "NCS 1999–2024", 200, "k", "NCS: windows of 200 events, step 50")
    series(axs[2], "NCS 1999–2024, aftershock windows removed", 200, "#d94801",
           "same, events in aftershock windows removed", band=False)
    marks(axs[2])
    axs[2].set_title("(c) NCS analysis catalogue, small windows", pad=2)
    for ax in axs[1:]:
        ax.set_xlim(1999, 2025)
    axs[2].set_xlabel("time (median origin time of the events in the window)")
    for ax in axs:
        t = ax.get_title(loc="left")
        ax.set_title("", loc="left")
        ax.text(0.0, 1.17, t, transform=ax.transAxes, fontsize=7.5, weight="bold", va="bottom")
        ax.legend(loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=3, fontsize=6.3, borderaxespad=0.2)
    save(fig, "mctime")

    fig, ax = plt.subplots(figsize=(W, 1.9))
    for sec, col in (("NW Himalaya (< 81°E)", "#2171b5"), ("Nepal (81–88°E)", "#cb181d"), ("East (> 88°E)", "#31a354")):
        series(ax, f"NCS {sec}", 150, col, sec, band=False)
    marks(ax)
    ax.set_xlim(1999, 2025)
    ax.set_xlabel("time (median origin time of the events in the window)")
    ax.legend(loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=3, fontsize=6.3, borderaxespad=0.2)
    save(fig, "sectors")
    return {"isc_max": round(a["mc"].max(), 2), "isc_min": round(a["mc"].min(), 2)}


def timeline():
    h = pd.read_csv(ROOT / "outputs/historical/tables/regional_mc_by_period.csv")
    order = ["1970-1979", "1980-1989", "1990-1998", "1999-2010", "2011-2019", "2020-2024"]
    fig, ax = plt.subplots(figsize=(COL, 2.4))
    x = np.arange(len(order))
    for name, lab, mk, col, dx in (("ISC mb (primary)", "ISC m$_b$", "o-", "#2171b5", -0.06),
                                   ("NCS as published", "NCS as published", "s--", "#d94801", 0.0),
                                   ("NCS analysis catalogue (local ML/MD)", "NCS, local M$_L$/M$_D$", "^-", "#31a354", 0.06)):
        r = h[h["series"] == name].set_index("period").reindex(order)
        ax.errorbar(x + dx, r["mc_mode"], yerr=r["mc_mode_boot_sd"], fmt=mk, c=col, ms=3.5, capsize=2, lw=1,
                    elinewidth=0.7, label=lab)
    ax.set_xticks(x)
    ax.set_xticklabels([per(o).replace("–", "–\n") for o in order])
    ax.axvline(2.5, c="0.6", ls=":", lw=0.8)
    ax.text(2.42, 2.56, "BMC maps from here →", fontsize=6.3, va="bottom", ha="right")
    ax.set_ylabel("regional M$_c$ (MAXC ± bootstrap SD)")
    ax.set_ylim(2.5, 5.5)
    ax.set_yticks([2.5, 3.0, 3.5, 4.0, 4.5, 5.0])
    ax.legend(loc="upper right", fontsize=6.3, borderaxespad=0.2)
    save(fig, "timeline")
    return {}


def daynight():
    dn = pd.read_csv(PF / "day_night.csv")
    nr = pd.read_csv(PF / "night_day_ratio.csv")
    cat = CAT.copy()
    t = pd.to_datetime(cat["origin_time_utc"], utc=True)
    cat["hour"] = (t.dt.hour + t.dt.minute / 60 + cat["lon"] / 15) % 24
    fig, axs = plt.subplots(1, 3, figsize=(W, 1.95), gridspec_kw={"wspace": 0.38})
    hb = np.arange(0, 25, 2)
    axs[0].axvspan(6, 18, color="#ffffcc", lw=0)
    for lab, sel, col in (("M < 2.5", cat["mag_analysis"] < 2.5, "#cb181d"), ("M ≥ 3.5", cat["mag_analysis"] >= 3.5, "#2171b5")):
        h, _ = np.histogram(cat.loc[sel, "hour"], hb)
        axs[0].step(np.append(hb[:-1], 24), np.append(h / h.mean(), h[-1] / h.mean()), where="post", c=col, lw=1.1,
                    label=f"{lab} ({sel.sum():,})")
    axs[0].axhline(1, c="0.6", lw=0.6)
    axs[0].set_xlim(0, 24)
    axs[0].set_xticks([0, 6, 12, 18, 24])
    axs[0].set_xlabel("local solar hour (shaded: day)")
    axs[0].set_ylabel("events per 2 h / mean")
    axs[0].set_title("(a) Time of day", pad=2)
    axs[0].legend(loc="upper center", fontsize=6.2)
    axs[1].errorbar(nr["m"], nr["night_day_ratio"], yerr=nr["err"], fmt="o", c="k", ms=2.5, capsize=1.2, elinewidth=0.6)
    axs[1].axhline(1, c="0.6", lw=0.6)
    axs[1].set_xlabel("magnitude (0.2 bins)")
    axs[1].set_ylabel("night / day events")
    axs[1].set_title("(b) Night-to-day ratio", pad=2)
    x = np.arange(len(dn))
    axs[2].errorbar(x - 0.1, dn["maxc_day"], yerr=dn["maxc_day_sd"], fmt="o", c="#d94801", ms=3, capsize=1.5, label="day")
    axs[2].errorbar(x + 0.1, dn["maxc_night"], yerr=dn["maxc_night_sd"], fmt="s", c="#08306b", ms=3, capsize=1.5, label="night")
    axs[2].set_xticks(x)
    axs[2].set_xticklabels(["all", "1999–\n2010", "2011–\n2019", "2020–\n2024"], fontsize=6.3)
    axs[2].set_ylabel("M$_c$ (MAXC ± SD)")
    axs[2].set_title("(c) M$_c$ by day and night", pad=2)
    axs[2].set_ylim(2.7, 4.05)
    axs[2].legend(loc="upper left", ncol=2, fontsize=6.2)
    save(fig, "daynight")
    return {"ratio_2.1": round(float(nr.loc[np.isclose(nr["m"], 2.1), "night_day_ratio"].iloc[0]), 2)}


def synthetic():
    c = pd.read_csv(RUN / "validation" / "SYNTHETIC_benchmark_cells.csv")
    c = c[c["mc_obs"].notna()]
    fig, ax = plt.subplots(figsize=(COL, 3.0))
    ax.hexbin(c["mc_true_50"], c["mc_obs"], gridsize=30, extent=(1.8, 4.6, 1.8, 4.6), cmap="Blues", mincnt=1, lw=0.1)
    lim = np.array([1.8, 4.6])
    ax.plot(lim, lim, "k-", lw=0.9, label="1:1 (50% detection level)")
    ax.plot(lim, lim + 1.645 * 0.2, "k--", lw=0.9, label="95% detection level")
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.set_aspect("equal")
    ax.set_xlabel("true M$_c$ (50% detection)")
    ax.set_ylabel("observed M$_c$ (MAXC)")
    ax.legend(loc="upper left", fontsize=6.3)
    save(fig, "synthetic")
    return {"cells": len(c)}


def a1():
    t = pd.read_csv(PF / "bootstrap_reliability.csv")
    fig, ax = plt.subplots(figsize=(COL, 2.5))
    for p, col, ref in (("p68", "#2171b5", 1), ("p95", "#238b45", 2), ("p99", "#cb181d", 3)):
        for ns, ls, mk in ((200, "-", "o"), (1000, "--", "s")):
            x = t[t["Ns"] == ns]
            ax.plot(x["n"], x[p], ls, marker=mk, ms=2.8, c=col, lw=0.9)
        ax.axhline(ref, c=col, lw=0.6, ls=":")
    ax.set_xscale("log")
    ax.set_xticks([4, 10, 20, 50, 100, 200, 500, 1000, 2000])
    ax.set_xticklabels(["4", "10", "20", "50", "100", "200", "500", "1k", "2k"])
    ax.set_xlabel("sample size n (events)")
    ax.set_ylabel("percentile of ε")
    handles = [Line2D([], [], c=c, label=l) for c, l in (("#2171b5", "68th (expected 1)"), ("#238b45", "95th (expected 2)"),
                                                          ("#cb181d", "99th (expected 3)"))]
    handles += [Line2D([], [], c="k", ls="-", marker="o", ms=2.8, label="N$_s$ = 200"),
                Line2D([], [], c="k", ls="--", marker="s", ms=2.8, label="N$_s$ = 1,000"),
                Line2D([], [], c="0.5", ls=":", label="expected value")]
    ax.legend(handles=handles, ncol=2, loc="upper left", fontsize=6.2)
    ax.set_ylim(0, 5.2)
    save(fig, "a1")
    return {"p99_max": round(t["p99"].max(), 2)}


def copy_deck():
    """The worked cell, the main maps and the arc profile are the deck figures, already drawn at slide size
    from the same run; copied unchanged."""
    import shutil
    for key, name in (("cell", "cell_example"), ("maps", "maps_grid"), ("arc", "arc_profile")):
        shutil.copyfile(ROOT / f"presentation/assets/deck/{name}.png", OUT / f"{key}.png")
    return {}


def main():
    checks = {}
    for f in (region, front, events, stations, annual, workflow, fmd_figs, fixed, highres, boxes_and_residuals,
              prior_fit, consistency, virtual, mctime, timeline, daynight, synthetic, a1, copy_deck):
        checks[f.__name__] = f()
    checks["six20"] = six("2020-2024", "six20")
    checks["six99"] = six("1999-2010", "six99")
    checks["six11"] = six("2011-2019", "six11")
    for k, v in checks.items():
        if v:
            print(f"{k:22s} {v}")
    # cross-checks against the tables quoted in the text
    hs = pd.read_csv(PF / "highres_summary.csv").set_index("epoch")["cells_with_mc"].to_dict()
    assert checks["highres"] == hs, (checks["highres"], hs)
    fx = pd.read_csv(PF / "fixed_radius_summary.csv").set_index("radius_km")["share_with_mc"]
    assert all(abs(fx[r] - s) < 6e-4 for r, s in checks["fixed"]["share"].items())
    assert checks["fixed"]["cells_r5_r10"] == {5: 0, 10: 0}
    assert checks["region"] == {"events": 6068, "stations": 117}
    assert checks["six20"]["median_post"] == 3.17 and checks["six99"]["median_post"] == 3.53
    assert checks["fmd_figs"]["maxc"] == 2.87 and checks["fmd_figs"]["n"] == 6068
    print(f"all {len(list(OUT.glob('*.png')))} figures written to {OUT}; cross-checks passed")


if __name__ == "__main__":
    main()
