"""Figures for the slide deck, drawn from the project's data and the frozen baseline run.

Every figure is drawn at the size it has on the slide (1 inch = 100 slide px) in Arial with one text
size, so text in every figure looks the same on every slide. Saved at 2x for sharpness.
Run: .venv/bin/python tools/deck_figures.py <baseline_run_id>
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from topic12.bmc import dist_km  # noqa: E402
from topic12.fmd import mc_val, r_density  # noqa: E402
from topic12.region import front_segments  # noqa: E402

RUN = sys.argv[1] if len(sys.argv) > 1 else "20261126T020335Z_bmc_baseline"
OUT = ROOT / "presentation" / "assets" / "deck"
OUT.mkdir(parents=True, exist_ok=True)
BLUE, RED, SUB, GREY, TINT, INK = "#1A218D", "#B81400", "#6B8EA8", "#9AA1B0", "#DDE3F5", "#1E2130"
FS = 16  # pt; at 100 px per inch this is ~22 px on the slide, close to the 24 px slide text, for every figure
plt.rcParams.update({
    "font.family": "Arial", "font.size": FS, "axes.titlesize": FS, "axes.labelsize": FS,
    "xtick.labelsize": FS, "ytick.labelsize": FS, "legend.fontsize": FS, "axes.edgecolor": "#55596A",
    "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK, "text.color": INK,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
})


def fig(w_px, h_px, **kw):
    return plt.subplots(figsize=(w_px / 100, h_px / 100), **kw)


def save(f, name):
    f.savefig(OUT / f"{name}.png", dpi=200)
    plt.close(f)
    print("written", name)


BAND = np.asarray(json.load(open(ROOT / "data/processed/region_band.geojson"))["features"][0]["geometry"]["coordinates"][0])
CAT = pd.read_csv(ROOT / "data/processed/analysis_catalog.csv")
SBE = pd.read_csv(ROOT / "data/processed/stations_by_epoch.csv")
EPOCHS = ["1999-2010", "2011-2019", "2020-2024"]


def map_axes(ax, xlim=(69.5, 97.5), ylim=(25, 37.5)):
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_aspect(1 / np.cos(np.deg2rad(31)))
    ax.set_xticks(range(70, 98, 5))
    ax.set_xticklabels([f"{x}°E" for x in range(70, 98, 5)])
    ax.set_yticks(range(26, 38, 4))
    ax.set_yticklabels([f"{y}°N" for y in range(26, 38, 4)])


def region():
    f, ax = fig(640, 470)
    ax.scatter(CAT["lon"], CAT["lat"], s=3, c=SUB, lw=0, label=f"NCS events ({len(CAT):,})")
    ax.fill(BAND[:, 0], BAND[:, 1], fc="none", ec=INK, lw=1.4, label="study band")
    for s in front_segments():
        ax.plot(s["coords"][:, 0], s["coords"][:, 1], "-", c=RED, lw=2)
    ax.plot([], [], "-", c=RED, lw=2, label="Himalayan front")
    st = SBE[SBE["selected"]].drop_duplicates("code")
    ax.scatter(st["lon"], st["lat"], marker="^", s=40, c="white", ec=BLUE, lw=1.2, zorder=5,
               label=f"stations used ({len(st)})")
    map_axes(ax, (69.5, 98.5), (21.5, 37.5))
    ax.set_yticks(range(22, 38, 4))
    ax.set_yticklabels([f"{y}°N" for y in range(22, 38, 4)])
    ax.legend(loc="upper right", ncol=1, markerscale=1.5, handletextpad=0.3, borderaxespad=0.1)
    f.tight_layout(pad=0.3)
    save(f, "region")


def events_per_year():
    ncs = pd.read_csv(ROOT / "data/processed/events_ncs.csv")
    years = np.arange(1970, 2025)
    bands = [(-np.inf, 3, "M < 3", "#C9D3EE"), (3, 4, "3 ≤ M < 4", SUB), (4, 5, "4 ≤ M < 5", BLUE), (5, np.inf, "M ≥ 5", RED)]
    f, ax = fig(720, 380)
    bottom = np.zeros(len(years))
    for lo, hi, lab, col in bands:
        n = ncs[(ncs["magnitude"] >= lo) & (ncs["magnitude"] < hi)].groupby("year").size().reindex(years, fill_value=0)
        ax.bar(years, n.values, bottom=bottom, color=col, width=0.85, label=lab)
        bottom += n.values
    ax.set_ylabel("NCS events per year")
    ax.set_xlim(1969, 2025)
    ax.legend(loc="upper left", ncol=2, handlelength=1, columnspacing=1)
    f.tight_layout(pad=0.3)
    save(f, "events_per_year")
    return int(len(ncs))


def stations_per_year():
    aud = ROOT / "outputs/audit_stations/tables"
    sy = pd.read_csv(aud / "station_year_picks.csv").set_index("sta")
    cmp_ = pd.read_csv(aud / "inventory_vs_picks.csv")
    inv = pd.read_csv(ROOT / "data/processed/stations_ncs.csv", parse_dates=["installed"])
    years = np.arange(1999, 2025)
    n_pick = [(sy[str(y)] > 0).sum() for y in years]
    n_inv = [(inv["installed"].dt.year <= y).sum() for y in years]
    closed = cmp_[cmp_["in_picks"] & ~cmp_["in_inventory"]]
    n_closed = [((closed["first_year"] <= y) & (closed["last_year"] >= y)).sum() for y in years]
    f, ax = fig(760, 340)
    ax.bar(years, n_closed, color="#F2C4BC", label="reporting, missing from today’s list")
    ax.plot(years, n_pick, "o-", c=BLUE, ms=5, lw=2, label="stations that reported (ISC readings)")
    ax.plot(years, n_inv, "s--", c=RED, ms=4, lw=1.5, label="today’s list, by installation year")
    ax.set_ylabel("stations")
    ax.set_xlim(1998.3, 2024.7)
    ax.legend(loc="upper left")
    f.tight_layout(pad=0.3)
    save(f, "stations_per_year")
    return {"closed_total": int(len(closed)), "n_pick_2020": int(n_pick[21])}


def history():
    h = pd.read_csv(ROOT / "outputs/historical/tables/regional_mc_by_period.csv")
    order = ["1970-1979", "1980-1989", "1990-1998", "1999-2010", "2011-2019", "2020-2024"]
    x = np.arange(len(order))
    f, ax = fig(667, 380)
    for name, col, mk, lab in [("ISC mb (primary)", BLUE, "o-", "ISC, mb (one scale throughout)"),
                               ("NCS as published", RED, "s--", "NCS as published"),
                               ("NCS analysis catalogue (local ML/MD)", SUB, "^-", "NCS, local ML/MD")]:
        d = h[h["series"] == name].set_index("period").reindex(order)
        ax.errorbar(x, d["mc_mode"], yerr=d["mc_mode_boot_sd"], fmt=mk, c=col, ms=6, lw=2, capsize=3, label=lab)
    ax.set_xticks(x)
    ax.set_xticklabels(["1970s", "1980s", "1990–98", "1999–10", "2011–19", "2020–24"])
    ax.set_ylabel("regional Mc (MAXC)")
    ax.set_ylim(2.5, 5.1)
    ax.axvline(2.5, c=GREY, lw=1, ls=":")
    ax.legend(loc="upper right")
    f.tight_layout(pad=0.3)
    save(f, "history")


def cell(lon=80.1, lat=29.9, epoch="2020-2024"):
    cells = pd.read_csv(ROOT / "outputs/runs" / RUN / "cells.csv")
    c = cells[(cells.support == "calibrated") & (cells.epoch == epoch)
              & np.isclose(cells.lon, lon) & np.isclose(cells.lat, lat)].iloc[0]
    cat = CAT[CAT.epoch == epoch]
    r = dist_km(lon, lat, cat["lon"].to_numpy(float), cat["lat"].to_numpy(float), "haversine")
    m = cat.loc[r <= c.radius_km, "mag_analysis"].to_numpy(float)
    assert len(m) == int(c.n_events), (len(m), c.n_events)
    mc_full = mc_val(m, "mode", 0.1)
    rng = np.random.default_rng(1)
    boots = np.array([mc_val(rng.choice(m, m.size, replace=True), "mode", 0.1) for _ in range(200)])
    f, ax = fig(1328, 400, ncols=3)
    xs, ys = r_density(m, m.min() - 1, m.max() + 1)
    ax[0].hist(m, bins=np.arange(m.min() - 0.05, m.max() + 0.1, 0.1), color=TINT, edgecolor=SUB)
    b = ax[0].twinx()
    b.plot(xs, ys, color=BLUE, lw=2)
    b.set_yticks([])
    b.set_ylim(0, ys.max() * 1.08)
    b.spines[["top", "right"]].set_visible(False)
    ax[0].axvline(mc_full, color=RED, ls="--", lw=2)
    ax[0].set_xlabel("magnitude (ML/MD)")
    ax[0].set_ylabel("events")
    ax[0].set_title(f"a  {len(m)} events within R; density peak {mc_full:.1f}", loc="left")
    vals, cnts = np.unique(boots, return_counts=True)
    ax[1].bar(vals, cnts, width=0.08, color=SUB)
    ax[1].axvline(boots.mean(), color=RED, ls="--", lw=2)
    ax[1].set_xlabel("Mc of each resample")
    ax[1].set_ylabel("resamples")
    ax[1].set_title(f"b  200 bootstraps: {boots.mean():.2f} ± {boots.std(ddof=1):.2f}", loc="left")
    x = np.linspace(1.8, 5.4, 400)
    for mu, sd, col, lab in [(c.mc_pred, c.sigma_pred, GREY, "prior"), (c.mc_obs, c.sigma_obs, SUB, "observed"),
                             (c.mc_post, c.sigma_post, BLUE, "posterior")]:
        ax[2].plot(x, stats.norm.pdf(x, mu, sd), color=col, lw=2.5, label=f"{lab} {mu:.2f} ± {sd:.2f}")
    ax[2].set_xlabel("Mc")
    ax[2].set_yticks([])
    ax[2].set_ylim(0, None)
    ax[2].set_xlim(1.8, 5.4)
    ax[2].set_xticks([2.0, 2.5, 3.0, 3.5, 4.0])
    ax[2].legend(loc="upper left", bbox_to_anchor=(0.40, 1.0), handlelength=1.2)
    ax[2].set_title("c  prior × observation", loc="left")
    f.tight_layout(pad=0.3, w_pad=1.5)
    save(f, "cell_example")
    return {"n": len(m), "boot": round(float(boots.mean()), 2), "boot_sd": round(float(boots.std(ddof=1)), 2)}


PLACES = [("Kashmir", 74.6, 35.4), ("Himachal", 77.0, 34.4), ("Uttarakhand", 80.2, 32.2),
          ("Nepal", 84.0, 30.6), ("Sikkim–Bhutan", 89.8, 29.4), ("Arunachal", 94.6, 30.0)]


def _mesh(e, col):
    """Cell values on a regular 0.1 degree lon/lat mesh (NaN outside the band)."""
    lon = np.round(np.arange(71.0, 97.0 + 1e-9, 0.1), 1)
    lat = np.round(np.arange(25.5, 37.0 + 1e-9, 0.1), 1)
    z = np.full((lat.size, lon.size), np.nan)
    i = np.searchsorted(lat, np.round(e["lat"].to_numpy(), 1))
    j = np.searchsorted(lon, np.round(e["lon"].to_numpy(), 1))
    z[i, j] = e[col].to_numpy(float)
    return lon, lat, z


def _map_frame(ax, title):
    ax.plot(BAND[:, 0], BAND[:, 1], c=INK, lw=0.9)
    map_axes(ax, (71.6, 96.4), (26.0, 35.6))
    ax.set_xticks([75, 80, 85, 90, 95])
    ax.set_xticklabels(["75°E", "80°E", "85°E", "90°E", "95°E"])
    ax.set_yticks([28, 32, 36])
    ax.set_yticklabels(["28°N", "32°N", "36°N"])
    ax.set_title(title, loc="left", fontweight="bold", color=BLUE)


def maps_grid():
    """Main-result figure: posterior Mc per period (2x2 with the change map), discrete colour classes."""
    from matplotlib.colors import BoundaryNorm, ListedColormap
    from matplotlib.patches import Patch
    import matplotlib.patheffects as pe
    cells = pd.read_csv(ROOT / "outputs/runs" / RUN / "cells.csv")
    c = cells[cells["support"] == "calibrated"].copy()
    c["obs"] = ~c["prior_only"].astype(bool)
    levels = np.arange(2.0, 4.51, 0.25)
    cmap = plt.get_cmap("viridis", len(levels) - 1)
    norm = BoundaryNorm(levels, cmap.N)
    f, axs = fig(1328, 720, nrows=2, ncols=2)
    axs = axs.ravel()
    for ax, ep in zip(axs, EPOCHS):
        e = c[c["epoch"] == ep]
        lon, lat, z = _mesh(e, "mc_post")
        _, _, o = _mesh(e, "obs")
        ax.pcolormesh(lon, lat, np.where(o == 1, z, np.nan), cmap=cmap, norm=norm, shading="nearest", rasterized=True)
        ax.pcolormesh(lon, lat, np.where(o == 0, z, np.nan), cmap=cmap, norm=norm, shading="nearest", alpha=0.35,
                      rasterized=True)
        st = SBE[(SBE["epoch"] == ep) & SBE["selected"]]
        ax.scatter(st["lon"], st["lat"], marker="^", s=34, c="white", ec="black", lw=0.9, zorder=5)
        med = e["mc_post"].median()
        _map_frame(ax, f"{ep.replace('-', '–')}   median Mc {med:.2f} · {len(st)} stations")
    for name, x, y in PLACES:
        axs[0].text(x, y, name, ha="center", va="center", fontsize=FS - 2, color=INK,
                    path_effects=[pe.withStroke(linewidth=3, foreground="white")], zorder=6)
    # change map
    a = c[c["epoch"] == "1999-2010"].set_index(["lon", "lat"])
    b = c[c["epoch"] == "2020-2024"].set_index(["lon", "lat"])
    d = (b["mc_post"] - a["mc_post"]).rename("d").reset_index()
    d["both"] = (a["obs"] & b["obs"]).reindex(pd.MultiIndex.from_frame(d[["lon", "lat"]])).to_numpy()
    lon, lat, z = _mesh(d, "d")
    _, _, o = _mesh(d, "both")
    dl = np.arange(-1.25, 1.26, 0.25)
    dcmap = plt.get_cmap("RdBu_r", len(dl) - 1)
    dnorm = BoundaryNorm(dl, dcmap.N)
    ax = axs[3]
    ax.pcolormesh(lon, lat, np.where(o == 1, z, np.nan), cmap=dcmap, norm=dnorm, shading="nearest", rasterized=True)
    ax.pcolormesh(lon, lat, np.where(o == 0, z, np.nan), cmap=dcmap, norm=dnorm, shading="nearest", alpha=0.35,
                  rasterized=True)
    better = (d["d"] < -0.125).mean() * 100
    _map_frame(ax, f"Change 2020–24 minus 1999–2010: lower in {better:.0f}% of cells")
    f.subplots_adjust(left=0.045, right=0.905, bottom=0.11, top=0.95, wspace=0.10, hspace=0.22)
    cax = f.add_axes([0.92, 0.57, 0.011, 0.36])
    cb = f.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax, ticks=[2.0, 2.5, 3.0, 3.5, 4.0, 4.5])
    cb.set_label("posterior Mc")
    cax2 = f.add_axes([0.92, 0.13, 0.011, 0.34])
    cb2 = f.colorbar(plt.cm.ScalarMappable(norm=dnorm, cmap=dcmap), cax=cax2, ticks=[-1, -0.5, 0, 0.5, 1])
    cb2.set_label("ΔMc (blue = better)")
    f.legend(handles=[Patch(fc=cmap(5), label="cell with local data"),
                      Patch(fc=cmap(5), alpha=0.35, label="no local data: prior only"),
                      plt.Line2D([], [], marker="^", ls="", mfc="white", mec="black", ms=8, label="station used")],
             loc="lower center", ncol=3, bbox_to_anchor=(0.47, -0.01), handlelength=1.2)
    save(f, "maps_grid")


ARC = [(72, 81, "NW Himalaya\n(J&K, HP, UK)"), (81, 88, "Nepal"), (88, 92, "Sikkim–\nBhutan"), (92, 97, "Arunachal")]


def arc_profile():
    """Median posterior Mc in 1 degree longitude bins along the arc, per period."""
    cells = pd.read_csv(ROOT / "outputs/runs" / RUN / "cells.csv")
    c = cells[cells["support"] == "calibrated"].copy()
    c["bin"] = np.floor(c["lon"]).astype(int) + 0.5
    f, ax = fig(1328, 430)
    for ep, col, mk in zip(EPOCHS, [GREY, SUB, BLUE], ["o", "s", "^"]):
        g = c[c["epoch"] == ep].groupby("bin")["mc_post"]
        med = g.median()
        ax.plot(med.index, med.values, mk + "-", c=col, lw=2.5, ms=7, label=ep.replace("-", "–"))
        ax.fill_between(med.index, g.quantile(0.25).values, g.quantile(0.75).values, color=col, alpha=0.12, lw=0)
    for a, b, name in ARC:
        ax.axvline(a, c=GREY, lw=1, ls=":")
        ax.text((a + b) / 2, 4.62, name, ha="center", va="top", color=INK)
    ax.set_xlim(72, 97)
    ax.set_ylim(2.2, 4.65)
    ax.set_xticks(range(72, 98, 2))
    ax.set_xticklabels([f"{x}°E" for x in range(72, 98, 2)])
    ax.set_ylabel("posterior Mc")
    ax.legend(loc="lower right", ncol=3, title="median per 1° of longitude (band: 25–75%)", title_fontsize=FS)
    f.tight_layout(pad=0.3)
    save(f, "arc_profile")


if __name__ == "__main__":
    region()
    print("ncs events", events_per_year())
    print(stations_per_year())
    history()
    print(cell())
    maps_grid()
    arc_profile()
