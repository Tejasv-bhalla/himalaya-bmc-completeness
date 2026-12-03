"""Reproduce, for the Himalaya, the figures of Mignan et al. (2011) that the baseline study did not show.

Paper item                                              -> function here
  Fig. 2   bulk FMD, Mc by MAXC and MBASS, b-value      -> fmd_bvalue
  Fig. 3   fixed-radius Mc maps (r = 5-75 km, Nmin 100) -> fixed_radius
  Fig. 4   high-resolution cell-only Mc, sigma0, sigma0 vs n -> highres
  Fig. 5   Mc vs d (boxes), iterative optimisation, residual histogram -> iterate
  Fig. 6   six-panel BMC maps with Mc contours          -> six_panels
  Fig. 7   Mc(d) model consistency between periods      -> consistency
  Fig. 9   Mc versus time, moving windows               -> mc_time
  Fig. A1  bootstrap reliability against sample size    -> bootstrap_reliability
  text     day versus night Mc                          -> day_night
  text     network planning with virtual stations       -> virtual_stations
(Fig. 1 and Fig. 8 are in the baseline figures. The paper's 0.05 deg grid is the sensitivity experiment
dbin005 in config/experiments.yaml.)

Inputs: data/processed/*, the newest baseline run in outputs/runs. Settings are the baseline's unless a
paper value is stated (radii, Nmin 100, window sizes). Everything is real data except bootstrap_reliability,
which is a synthetic test, as in the paper's appendix.
Outputs: outputs/paper_figures/{tables,figures}/, manifest.json
Run:  python -m topic12.paper_figures [part ...]      (no argument = all parts)
"""

from __future__ import annotations

import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import curve_fit

from .bmc import TAIWAN_PRIOR, _powerlaw, bmc_bayes, dist_km, kth_nearest, mc_geogr, mc_pred_from
from .fmd import b_value, fmd, mc_val
from .paths import CONFIG, OUTPUTS, PROCESSED, load_config
from .provenance import write_manifest
from .rcompat import r_round, r_sd
from .region import front_segments
from .run_bmc import band_grid, settings, stations_for

OUT = OUTPUTS / "paper_figures"
TAB, FIG = OUT / "tables", OUT / "figures"
S = settings("baseline")
SEED = S["seed"]
NBOOT = S["n_bootstrap"]          # 200, as in the paper
DIST = S["dist_calc"]
EPOCHS = [f"{a}-{b}" for a, b in S["epochs"]]
NCHUNK = 20                       # fixed, so results do not depend on the number of CPU cores
Z99 = 2.576                       # 99% two-sided normal bound, as the paper's Fig. 9
RADII = [5, 10, 20, 50, 75]       # paper Fig. 3
NMIN_FIX = 100                    # paper Fig. 3
CONTOURS = [2.5, 3.0]             # Himalayan analogue of the paper's Mc 2.0 / 2.4 contours
SECTORS = [("NW Himalaya (< 81°E)", -np.inf, 81), ("Nepal (81–88°E)", 81, 88), ("East (> 88°E)", 88, np.inf)]
MAINSHOCKS = [("Kashmir 2005", "2005-10-08"), ("Gorkha 2015", "2015-04-25")]
TAIWAN = TAIWAN_PRIOR[S["kth"]]
MIN_SEP = 30.0                    # km between a virtual station and any other station


# ------------------------------------------------------------------ data
def catalogue(epoch: str | None = None) -> pd.DataFrame:
    cat = pd.read_csv(PROCESSED / "analysis_catalog.csv")
    cat = cat.dropna(subset=["lon", "lat", "mag_analysis"])
    cat["time"] = pd.to_datetime(cat["origin_time_utc"], utc=True)
    return cat if epoch is None else cat[cat["epoch"] == epoch]


def seism(cat: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({"lon": cat["lon"].to_numpy(float), "lat": cat["lat"].to_numpy(float),
                         "m": cat["mag_analysis"].to_numpy(float)})


def baseline_dir():
    return sorted((OUTPUTS / "runs").glob("*_bmc_baseline"))[-1]


def baseline_cells(support: str = "calibrated") -> pd.DataFrame:
    c = pd.read_csv(baseline_dir() / "cells.csv")
    return c[c["support"] == support].copy()


def baseline_priors() -> pd.DataFrame:
    return pd.read_csv(baseline_dir() / "priors.csv")


def decimal_year(t: pd.Series) -> np.ndarray:
    t = pd.to_datetime(t, utc=True)
    start = pd.to_datetime(t.dt.year.astype(str) + "-01-01", utc=True)
    days = np.where(t.dt.is_leap_year, 366.0, 365.0)
    return (t.dt.year + (t - start).dt.total_seconds() / 86400 / days).to_numpy(float)


# ------------------------------------------------------------------ estimators
def boot(m: np.ndarray, method: str, rng, n: int = NBOOT) -> np.ndarray:
    return np.array([mc_val(rng.choice(m, m.size, replace=True), method) for _ in range(n)])


def shi_bolt(m: np.ndarray, mc: float, mbin: float = 0.1) -> float:
    """Shi & Bolt (1982) standard error of the Aki b-value."""
    x = m[m > mc - mbin / 2]
    n = len(x)
    b = b_value(m, mc, mbin)
    return float(2.3 * b**2 * np.sqrt(np.sum((x - x.mean()) ** 2) / (n * (n - 1))))


def mc_and_b(m: np.ndarray, method: str, rng) -> dict:
    """Paper definition: Mc = mean of 200 bootstrap Mc, sigma0 their SD; b by Aki above Mc (rounded to
    the bin), with the Shi-Bolt error and the bootstrap SD of b (each resample with its own Mc)."""
    mcs, bs = [], []
    for _ in range(NBOOT):
        r = rng.choice(m, m.size, replace=True)
        mc = mc_val(r, method)
        mcs.append(mc)
        bs.append(b_value(r, mc) if np.isfinite(mc) else np.nan)
    mc = float(np.nanmean(mcs))
    used = r_round(mc, 1)
    return {"mc": mc, "mc_sd": float(np.nanstd(mcs, ddof=1)), "mc_used": used, "b": b_value(m, used),
            "b_shibolt": shi_bolt(m, used), "b_boot_sd": float(np.nanstd(bs, ddof=1)),
            "n_above": int((m > used - 0.05).sum())}


def fit_powerlaw(d: np.ndarray, mc: np.ndarray, p0=None) -> dict:
    """Least-squares fit of Mc = c1 d^c2 + c3 with c1 > 0 and 0 < c2 < 1, as in the paper."""
    ok = np.isfinite(d) & np.isfinite(mc)
    p0 = p0 or [TAIWAN["c1"], TAIWAN["c2"], TAIWAN["c3"]]
    popt, _ = curve_fit(_powerlaw, d[ok], mc[ok], p0=p0, bounds=([1e-6, 1e-6, -np.inf], [np.inf, 1.0, np.inf]),
                        maxfev=50000)
    resid = mc[ok] - _powerlaw(d[ok], *popt)
    return {"c1": float(popt[0]), "c2": float(popt[1]), "c3": float(popt[2]), "sigma": r_sd(resid),
            "n_fit": int(ok.sum()), "at_bound": bool(popt[1] > 0.999 or popt[1] < 1e-5 or popt[0] < 1e-5)}


# ------------------------------------------------------------------ parallel helpers
def _obs_chunk(args):
    sm, st, grid, kw, seed = args
    return mc_geogr(sm, grid=grid, stations=st, rng=np.random.default_rng(seed), **kw)


def obs_map(pool, sm, st, grid, seed: list, **kw) -> pd.DataFrame:
    """mc_geogr split into NCHUNK pieces of the grid, each with its own random stream."""
    base = dict(method="mode", mbin=S["mbin"], dbin=S["dbin_deg"], nmin=S["nmin"], kth=S["kth"],
                dist_calc=DIST, n_bootstrap=NBOOT)
    base.update(kw)
    parts = np.array_split(np.arange(len(grid)), NCHUNK)
    jobs = [(sm, st, grid.iloc[ix].reset_index(drop=True), base, [*seed, i]) for i, ix in enumerate(parts)]
    return pd.concat(list(pool.map(_obs_chunk, jobs)), ignore_index=True)


# ------------------------------------------------------------------ plotting helpers
def plt_():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "axes.spines.top": False,
                         "axes.spines.right": False})
    return plt


BAND = np.asarray(json.load(open(PROCESSED / "region_band.geojson"))["features"][0]["geometry"]["coordinates"][0])


def mesh(e: pd.DataFrame, col: str, dbin: float = 0.1):
    lon = np.round(np.arange(70.0, 96.0 + 1e-9, dbin), 2)
    lat = np.round(np.arange(26.0, 36.0 + 1e-9, dbin), 2)
    z = np.full((lat.size, lon.size), np.nan)
    i = np.searchsorted(lat, np.round(e["lat"].to_numpy(float), 2))
    j = np.searchsorted(lon, np.round(e["lon"].to_numpy(float), 2))
    z[i, j] = e[col].to_numpy(float)
    return lon, lat, z


def frame(ax, stations=None, title=None):
    ax.plot(BAND[:, 0], BAND[:, 1], c="0.25", lw=0.7)
    for s in front_segments():
        ax.plot(s["coords"][:, 0], s["coords"][:, 1], "-", c="#a50f15", lw=0.9)
    if stations is not None and len(stations):
        ax.scatter(stations["lon"], stations["lat"], marker="^", s=12, c="w", ec="k", lw=0.5, zorder=5)
    ax.set_xlim(71.5, 96.5)
    ax.set_ylim(26.0, 36.0)
    ax.set_aspect(1 / np.cos(np.deg2rad(31)))
    ax.set_xticks([75, 80, 85, 90, 95])
    ax.set_xticklabels(["75°E", "80°E", "85°E", "90°E", "95°E"], fontsize=7)
    ax.set_yticks([28, 32, 36])
    ax.set_yticklabels(["28°N", "32°N", "36°N"], fontsize=7)
    if title:
        ax.set_title(title, loc="left", fontsize=8.5)


def mc_norm(plt, lo=2.0, hi=4.5):
    from matplotlib.colors import BoundaryNorm
    levels = np.arange(lo, hi + 0.01, 0.25)
    cmap = plt.get_cmap("viridis", len(levels) - 1)
    return cmap, BoundaryNorm(levels, cmap.N)


def map_panel(ax, e, col, cmap, norm, dbin=0.1, contours=False):
    lon, lat, z = mesh(e, col, dbin)
    im = ax.pcolormesh(lon, lat, z, cmap=cmap, norm=norm, shading="nearest", rasterized=True)
    if contours:
        zz = np.ma.masked_invalid(z)
        ax.contour(lon, lat, zz, levels=CONTOURS, colors=["w", "k"], linewidths=0.7)
    return im


def stations_of(epoch: str) -> pd.DataFrame:
    return stations_for(epoch, S)


def save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / f"{name}.png", dpi=170, bbox_inches="tight")
    import matplotlib.pyplot as plt
    plt.close(fig)
    print("  figure", name, flush=True)


def table(df: pd.DataFrame, name: str) -> pd.DataFrame:
    TAB.mkdir(parents=True, exist_ok=True)
    df.to_csv(TAB / f"{name}.csv", index=False)
    print(df.round(3).to_string(index=False), flush=True)
    return df


# ================================================================== Fig. 2: FMD and b-value
def fmd_bvalue(pool=None) -> None:
    rng = np.random.default_rng([SEED, 2])
    cat = catalogue()
    sets = [("1999-2024", cat)] + [(ep, cat[cat["epoch"] == ep]) for ep in EPOCHS]
    rows = []
    for name, d in sets:
        m = d["mag_analysis"].to_numpy(float)
        for meth, tag in (("mode", "MAXC"), ("mbass", "MBASS")):
            rows.append({"period": name, "method": tag, "n": len(m), **mc_and_b(m, meth, rng)})
    t = table(pd.DataFrame(rows), "fmd_bvalue")

    plt = plt_()

    def panel(ax, m, sub, title, legend=True):
        f = fmd(m, 0.1)
        ax.semilogy(f["mi"], f["Ni"], "s", ms=3.5, mfc="none", c="k", label="cumulative FMD")
        nz = f["ni"] > 0
        ax.semilogy(f["mi"][nz], f["ni"][nz], "^", ms=3.5, c="0.55", label="non-cumulative FMD")
        for _, r in sub.iterrows():
            col = "#2171b5" if r["method"] == "MAXC" else "#cb181d"
            mm = np.linspace(r["mc_used"], m.max(), 50)
            a = np.log10(r["n_above"]) + r["b"] * r["mc_used"]
            ax.semilogy(mm, 10 ** (a - r["b"] * mm), "-", c=col, lw=1.3,
                        label=f"{r['method']}: Mc {r['mc']:.2f} ± {r['mc_sd']:.2f}, b {r['b']:.2f} ± {r['b_boot_sd']:.2f}")
            ax.axvline(r["mc_used"], c=col, ls=":", lw=1)
        ax.set_xlabel("magnitude (NDI local scale)")
        ax.set_ylabel("number of events")
        ax.set_title(title, loc="left")
        if legend:
            ax.legend(fontsize=7, loc="upper right")

    m = cat["mag_analysis"].to_numpy(float)
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.0), sharey=True)
    for ax, meth in zip(axs, ("MAXC", "MBASS")):
        sub = t[(t["period"] == "1999-2024") & (t["method"] == meth)]
        panel(ax, m, sub, f"({'a' if meth == 'MAXC' else 'b'}) 1999–2024, all {len(m):,} events, Mc by {meth}")
    save(fig, "fmd_bulk")
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.0), sharey=True)
    for ax, ep in zip(axs, EPOCHS):
        d = cat[cat["epoch"] == ep]["mag_analysis"].to_numpy(float)
        panel(ax, d, t[t["period"] == ep], f"{ep.replace('-', '–')} ({len(d):,} events)")
    save(fig, "fmd_periods")


# ================================================================== Fig. 3: fixed radius
def _fixed_chunk(args):
    grid, lon, lat, m, seed = args
    rng = np.random.default_rng(seed)
    rows = []
    for lo, la in grid:
        d = dist_km(lo, la, lon, lat, DIST)
        for r in RADII:
            mi = m[d <= r]
            row = {"lon": lo, "lat": la, "radius_km": r, "n_events": len(mi)}
            if len(mi) >= NMIN_FIX:
                for meth, tag in (("mode", "maxc"), ("mbass", "mbass")):
                    b = boot(mi, meth, rng)
                    row[f"mc_{tag}"] = r_round(float(np.nanmean(b)), 1)
                    row[f"sd_{tag}"] = float(np.nanstd(b, ddof=1))
            rows.append(row)
    return pd.DataFrame(rows)


def fixed_radius(pool) -> None:
    cat = catalogue()
    g = band_grid(S)[["lon", "lat"]].to_numpy()
    parts = np.array_split(np.arange(len(g)), NCHUNK)
    jobs = [(g[ix], cat["lon"].to_numpy(float), cat["lat"].to_numpy(float), cat["mag_analysis"].to_numpy(float),
             [SEED, 3, i]) for i, ix in enumerate(parts)]
    c = pd.concat(list(pool.map(_fixed_chunk, jobs)), ignore_index=True)
    c["diff"] = c["mc_mbass"] - c["mc_maxc"]
    TAB.mkdir(parents=True, exist_ok=True)
    c.to_csv(TAB / "fixed_radius_cells.csv", index=False)
    rows = []
    for r, x in c.groupby("radius_km"):
        rows.append({"radius_km": r, "cells": len(x), "share_with_mc": x["mc_maxc"].notna().mean(),
                     "median_events": x["n_events"].median(), "median_mc_maxc": x["mc_maxc"].median(),
                     "median_mc_mbass": x["mc_mbass"].median(), "median_diff": x["diff"].median(),
                     "share_mbass_higher": (x["diff"].dropna() > 0).mean(),
                     "median_sd_maxc": x["sd_maxc"].median()})
    table(pd.DataFrame(rows), "fixed_radius_summary")
    fixed_radius_plot()


def fixed_radius_plot(pool=None) -> None:
    c = pd.read_csv(TAB / "fixed_radius_cells.csv")
    plt = plt_()
    from matplotlib.colors import BoundaryNorm
    cmap, norm = mc_norm(plt)
    dl = np.arange(-1.0, 1.01, 0.25)
    dcmap = plt.get_cmap("RdBu_r", len(dl) - 1)
    dnorm = BoundaryNorm(dl, dcmap.N)
    fig, axs = plt.subplots(3, len(RADII), figsize=(19, 5.6), gridspec_kw={"hspace": 0.32, "wspace": 0.12})
    for j, r in enumerate(RADII):
        x = c[c["radius_km"] == r]
        share = x["mc_maxc"].notna().mean() * 100
        for i, (col, lab) in enumerate((("mc_maxc", "Mc MAXC"), ("mc_mbass", "Mc MBASS"), ("diff", "MBASS − MAXC"))):
            ax = axs[i, j]
            if col == "diff":
                im2 = map_panel(ax, x, col, dcmap, dnorm)
            else:
                im = map_panel(ax, x, col, cmap, norm, contours=True)
            frame(ax, title=f"r = {r} km: {lab}" + (f"  ({share:.0f}% of cells)" if i == 0 else ""))
    fig.colorbar(im, ax=axs[:2, :].ravel().tolist(), shrink=0.6, label="Mc", ticks=np.arange(2, 4.6, 0.5))
    fig.colorbar(im2, ax=axs[2, :].ravel().tolist(), shrink=0.8, label="ΔMc")
    save(fig, "fixed_radius")


# ================================================================== Fig. 4: high resolution
def highres(pool) -> pd.DataFrame:
    g = band_grid(S)
    out = []
    for k, ep in enumerate(EPOCHS):
        st = stations_of(ep)
        o = obs_map(pool, seism(catalogue(ep)), None, g, [SEED, 4, k], mapping="grid")
        o["d_kth"] = kth_nearest(o, st, S["kth"], DIST)
        o["epoch"] = ep
        out.append(o)
    c = pd.concat(out, ignore_index=True)
    TAB.mkdir(parents=True, exist_ok=True)
    c.to_csv(TAB / "highres_cells.csv", index=False)
    rows = []
    for ep, x in c.groupby("epoch"):
        o = x[x["mc_obs"].notna()]
        rho = stats.spearmanr(o["n_events"], o["sigma_obs"])
        rows.append({"epoch": ep, "cells": len(x), "cells_with_mc": len(o), "share_with_mc": len(o) / len(x),
                     "median_events": o["n_events"].median(), "median_mc": o["mc_obs"].median(),
                     "median_sigma0": o["sigma_obs"].median(), "share_sigma0_zero": (o["sigma_obs"] == 0).mean(),
                     "spearman_n_sigma0": rho.statistic, "spearman_p": rho.pvalue})
    table(pd.DataFrame(rows), "highres_summary")

    plt = plt_()
    cmap, norm = mc_norm(plt)
    from matplotlib.colors import BoundaryNorm
    sl = np.arange(0, 0.61, 0.1)
    scmap = plt.get_cmap("magma_r", len(sl) - 1)
    snorm = BoundaryNorm(sl, scmap.N)
    fig, axs = plt.subplots(3, 3, figsize=(16, 9.5), gridspec_kw={"width_ratios": [1, 1, 0.55]})
    for i, ep in enumerate(EPOCHS):
        x = c[c["epoch"] == ep]
        st = stations_of(ep)
        im = map_panel(axs[i, 0], x, "mc_obs", cmap, norm)
        frame(axs[i, 0], st, f"{ep}: Mc from events inside each 0.1° cell (≥ 4 events)")
        im2 = map_panel(axs[i, 1], x, "sigma_obs", scmap, snorm)
        frame(axs[i, 1], st, f"{ep}: bootstrap σ0")
        o = x[x["mc_obs"].notna()]
        axs[i, 2].scatter(o["n_events"], o["sigma_obs"], s=6, alpha=0.5, c="k", lw=0)
        axs[i, 2].set_xscale("log")
        axs[i, 2].set_xlabel("events in cell, n")
        axs[i, 2].set_ylabel("σ0")
        axs[i, 2].set_title(f"{ep}: σ0 vs n ({len(o)} cells)", loc="left")
        fig.colorbar(im, ax=axs[i, 0], shrink=0.8, label="Mc")
        fig.colorbar(im2, ax=axs[i, 1], shrink=0.8, label="σ0")
    fig.tight_layout()
    save(fig, "highres")
    return c


# ================================================================== Fig. 5: iterative optimisation
def iterate(pool) -> None:
    hr = pd.read_csv(TAB / "highres_cells.csv")
    g = band_grid(S)
    base = baseline_cells()
    rows, finals, round_cells = [], [], []
    dgrid = np.linspace(5, 900, 400)
    for k, ep in enumerate(EPOCHS):
        st = stations_of(ep)
        sm = seism(catalogue(ep))
        h = hr[hr["epoch"] == ep]
        fit = fit_powerlaw(h["d_kth"].to_numpy(float), h["mc_obs"].to_numpy(float))
        rows.append({"epoch": ep, "round": 0, "source": "cell-only map (Fig. 4)",
                     "cells_with_mc": int(h["mc_obs"].notna().sum()), **fit, "rms_change": np.nan, "max_change": np.nan})
        prev = fit
        obs = None
        for i in (1, 2, 3):
            obs = obs_map(pool, sm, st, g, [SEED, 5, k, i], mapping="circle.opt", params=prev)
            fit = fit_powerlaw(obs["d_kth"].to_numpy(float), obs["mc_obs"].to_numpy(float),
                               p0=[prev["c1"], prev["c2"], prev["c3"]])
            dmax = np.nanmax(obs.loc[obs["mc_obs"].notna(), "d_kth"])
            dd = dgrid[dgrid <= dmax]
            ch = mc_pred_from(fit, dd) - mc_pred_from(prev, dd)
            rows.append({"epoch": ep, "round": i, "source": "adaptive-radius map from previous round's curve",
                         "cells_with_mc": int(obs["mc_obs"].notna().sum()), **fit,
                         "rms_change": float(np.sqrt(np.mean(ch**2))), "max_change": float(np.max(np.abs(ch)))})
            rc = obs[["lon", "lat", "mc_obs", "sigma_obs", "n_events", "d_kth", "radius_km"]].copy()
            rc["epoch"], rc["round"] = ep, i
            round_cells.append(rc)
            prev = fit
        post = bmc_bayes(obs, mc_pred_from(prev, obs["d_kth"]), np.full(len(obs), prev["sigma"]))
        post["epoch"] = ep
        b = base[base["epoch"] == ep][["lon", "lat", "mc_post"]]
        m = post.merge(b, on=["lon", "lat"], suffixes=("", "_base"))
        dpost = m["mc_post"] - m["mc_post_base"]
        finals.append({"epoch": ep, "median_post_iterated": post["mc_post"].median(),
                       "median_post_baseline": b["mc_post"].median(), "mean_diff": dpost.mean(),
                       "mean_abs_diff": dpost.abs().mean(), "share_abs_diff_gt_0.2": (dpost.abs() > 0.2).mean(),
                       "cells_with_mc_iterated": int(post["mc_obs"].notna().sum()),
                       "cells_with_mc_baseline": int(base[base["epoch"] == ep]["mc_obs"].notna().sum())})
    table(pd.DataFrame(rows), "iteration_rounds")
    table(pd.DataFrame(finals), "iteration_vs_baseline")
    pd.concat(round_cells, ignore_index=True).to_csv(TAB / "iteration_cells.csv", index=False)
    fig5()


def fig5() -> None:
    hr = pd.read_csv(TAB / "highres_cells.csv")
    it = pd.read_csv(TAB / "iteration_rounds.csv")
    rc = pd.read_csv(TAB / "iteration_cells.csv")
    base = baseline_cells()
    pri = baseline_priors()
    plt = plt_()
    fig, axs = plt.subplots(2, 3, figsize=(16, 8.4))
    d = np.linspace(5, 700, 300)
    reds = ["#fcbba1", "#fb6a4a", "#cb181d", "#67000d"]
    rows = []
    for j, ep in enumerate(EPOCHS):
        ax = axs[0, j]
        h = hr[(hr["epoch"] == ep) & hr["mc_obs"].notna()]
        bins = np.arange(0, 701, 50)
        h = h.assign(bin=pd.cut(h["d_kth"], bins, labels=(bins[:-1] + 25)))
        groups = [(float(b), x["mc_obs"].to_numpy()) for b, x in h.groupby("bin", observed=True) if len(x) >= 5]
        if groups:
            ax.boxplot([x for _, x in groups], positions=[b for b, _ in groups], widths=30, showfliers=False,
                       manage_ticks=False, patch_artist=True, boxprops={"facecolor": "#deebf7", "lw": 0.7},
                       medianprops={"color": "k"})
        ax.plot(d, mc_pred_from(TAIWAN, d), "--", c="#2171b5", lw=1.4, label="Taiwan prior (k = 4)")
        p = pri[(pri["epoch"] == ep) & (pri["support"] == "calibrated")].iloc[0]
        ax.plot(d, mc_pred_from(p, d), "-", c="#238b45", lw=2, label=f"calibrated (used), σ {p['sigma']:.2f}")
        for _, r in it[it["epoch"] == ep].iterrows():
            ax.plot(d, mc_pred_from(r, d), "-", c=reds[int(r["round"])], lw=1.2,
                    label=f"round {int(r['round'])}: {r['c1']:.3g} d^{r['c2']:.3g} {r['c3']:+.3g}, σ {r['sigma']:.2f}")
        ax.set_xlim(0, 700)
        ax.set_ylim(0.5, 5.5)
        ax.set_xlabel("distance to 4th-nearest station d4 (km)")
        ax.set_ylabel("Mc")
        ax.set_title(f"({'abc'[j]}) {ep}: boxes = cell-only Mc (Fig. 4) per 50 km of d4", loc="left")
        ax.legend(fontsize=6.3, loc="lower right")
        # residual histogram (paper Fig. 5b): calibrated prior on the baseline observations, and round 3
        ax = axs[1, j]
        e = base[(base["epoch"] == ep) & base["mc_obs"].notna()]
        res = (e["mc_obs"] - e["mc_pred"]).to_numpy()
        r3 = it[(it["epoch"] == ep) & (it["round"] == 3)].iloc[0]
        x3 = rc[(rc["epoch"] == ep) & (rc["round"] == 3) & rc["mc_obs"].notna()]
        res3 = (x3["mc_obs"] - mc_pred_from(r3, x3["d_kth"])).to_numpy()
        hb = np.arange(-1.6, 1.61, 0.1)
        ax.hist(res, hb, density=True, color="#a1d99b", ec="w", lw=0.4, label="observed − calibrated prior")
        ax.hist(res3, hb, density=True, histtype="step", color="#67000d", lw=1.2, label="observed − round-3 curve")
        xx = np.linspace(-1.6, 1.6, 300)
        mu, sd = res.mean(), res.std(ddof=1)
        ax.plot(xx, stats.norm.pdf(xx, mu, sd), "k-", lw=1.2, label=f"normal fit: mean {mu:+.2f}, σ {sd:.2f}")
        ax.plot(xx, stats.norm.pdf(xx, 0, TAIWAN["sigma"]), ":", c="#2171b5", lw=1.2, label="Taiwan σ 0.18")
        ax.set_xlabel("Mc residual (observed − predicted)")
        ax.set_ylabel("density")
        ax.set_title(f"({'def'[j]}) {ep}: residuals, {len(res):,} cells", loc="left")
        ax.legend(fontsize=6.5, loc="upper left")
        rows.append({"epoch": ep, "n": len(res), "mean": mu, "sd": sd, "skew": stats.skew(res),
                     "share_within_1sd": float((np.abs(res - mu) <= sd).mean()),
                     "share_within_2sd": float((np.abs(res - mu) <= 2 * sd).mean()),
                     "round3_mean": res3.mean(), "round3_sd": res3.std(ddof=1)})
    fig.tight_layout()
    save(fig, "mc_distance_boxes")
    table(pd.DataFrame(rows), "residual_normal_fit")


# ================================================================== Fig. 6: six panels
def six_panels(pool=None) -> None:
    c = baseline_cells()
    plt = plt_()
    cmap, norm = mc_norm(plt)
    from matplotlib.colors import BoundaryNorm
    sl = np.arange(0, 0.61, 0.1)
    scmap = plt.get_cmap("magma_r", len(sl) - 1)
    snorm = BoundaryNorm(sl, scmap.N)
    rows = []
    for ep in EPOCHS:
        e = c[c["epoch"] == ep]
        st = stations_of(ep)
        fig, axs = plt.subplots(2, 3, figsize=(17, 6.6))
        panels = [("mc_obs", "(a) observed Mc (adaptive radius)", True), ("mc_pred", "(c) prior Mc from d4", True),
                  ("mc_post", "(e) posterior Mc (BMC)", True), ("sigma_obs", "(b) σ0 of the observed Mc", False),
                  ("sigma_pred", "(d) σ of the prior (one value)", False),
                  ("sigma_post", "(f) posterior σ", False)]
        for ax, (col, lab, is_mc) in zip(axs.ravel(), panels):
            if is_mc:
                im = map_panel(ax, e, col, cmap, norm, contours=True)
            else:
                ims = map_panel(ax, e, col, scmap, snorm)
            frame(ax, st, f"{ep.replace('-', '–')}  {lab}")
        fig.colorbar(im, ax=axs[0, :].tolist(), shrink=0.85, label="Mc (contours: white 2.5, black 3.0)")
        fig.colorbar(ims, ax=axs[1, :].tolist(), shrink=0.85, label="standard deviation")
        save(fig, f"six_panel_{ep}")
        for col in ("mc_obs", "mc_pred", "mc_post"):
            v = e[col].dropna()
            rows.append({"epoch": ep, "map": col, "cells": len(v), "share_le_2.5": (v <= 2.5).mean(),
                         "share_le_3.0": (v <= 3.0).mean(), "median": v.median()})
    table(pd.DataFrame(rows), "contour_areas")


# ================================================================== Fig. 7: consistency over time
def consistency(pool=None) -> None:
    c = baseline_cells()
    pri = baseline_priors()
    o = c[c["mc_obs"].notna()]
    resid_t = o["mc_obs"] - mc_pred_from(TAIWAN, o["d_kth"])
    pooled = dict(TAIWAN)
    pooled["c3"] = TAIWAN["c3"] + resid_t.mean()
    pooled["sigma"] = r_sd(o["mc_obs"] - mc_pred_from(pooled, o["d_kth"]))
    bins = np.arange(0, 751, 50)
    rows, curves = [], []
    for ep in EPOCHS:
        e = o[o["epoch"] == ep].copy()
        e["bin"] = pd.cut(e["d_kth"], bins, labels=bins[:-1] + 25)
        g = e.groupby("bin", observed=True)["mc_obs"].agg(["mean", "std", "size"]).reset_index()
        g = g[g["size"] >= 20]
        g["model"] = mc_pred_from(pooled, g["bin"].astype(float))
        g["dev"] = g["mean"] - g["model"]
        g["epoch"] = ep
        curves.append(g)
        p = pri[(pri["epoch"] == ep) & (pri["support"] == "calibrated")].iloc[0]
        rows.append({"epoch": ep, "c3_period": p["c3"], "c3_pooled": pooled["c3"], "sigma_pooled": pooled["sigma"],
                     "shift_vs_pooled": p["c3"] - pooled["c3"], "bins": len(g), "max_abs_bin_dev": g["dev"].abs().max(),
                     "mean_bin_dev": g["dev"].mean(), "share_bins_within_0.1": (g["dev"].abs() <= 0.1).mean(),
                     "share_bins_within_1sigma": (g["dev"].abs() <= pooled["sigma"]).mean()})
    table(pd.DataFrame(rows), "consistency")
    cv = pd.concat(curves, ignore_index=True)
    cv.to_csv(TAB / "consistency_bins.csv", index=False)

    plt = plt_()
    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    d = np.linspace(5, 750, 300)
    mp = mc_pred_from(pooled, d)
    ax.fill_between(d, mp - pooled["sigma"], mp + pooled["sigma"], color="0.88", label="±1σ of the 1999–2024 model")
    ax.plot(d, mp, "-", c="0.35", lw=2,
            label=f"1999–2024 model: 5.96 d4^0.0803 {pooled['c3']:+.3f}, σ {pooled['sigma']:.2f}")
    for ep, col, mk in zip(EPOCHS, ["#6baed6", "#fd8d3c", "#31a354"], ["o", "s", "^"]):
        g = cv[cv["epoch"] == ep]
        p = pri[(pri["epoch"] == ep) & (pri["support"] == "calibrated")].iloc[0]
        ax.errorbar(g["bin"].astype(float), g["mean"], yerr=g["std"] / np.sqrt(g["size"]), fmt=mk, c=col, ms=5,
                    capsize=2, label=f"{ep}: mean observed Mc per 50 km (± SE)")
        ax.plot(d, mc_pred_from(p, d), "--", c=col, lw=1, label=f"{ep} calibrated curve (c3 {p['c3']:.3f})")
    ax.set_xlabel("distance to 4th-nearest station d4 (km)")
    ax.set_ylabel("Mc")
    ax.set_xlim(0, 750)
    ax.legend(fontsize=6.8, loc="lower right")
    save(fig, "consistency")


# ================================================================== Fig. 9: Mc versus time
def moving(t: np.ndarray, m: np.ndarray, size: int, step: int, rng) -> pd.DataFrame:
    o = np.argsort(t)
    t, m = t[o], m[o]
    rows = []
    for s in range(0, len(m) - size + 1, step):
        b = boot(m[s:s + size], "mode", rng)
        rows.append({"t_start": t[s], "t_end": t[s + size - 1], "t_mid": float(np.median(t[s:s + size])),
                     "mc": float(np.nanmean(b)), "sd": float(np.nanstd(b, ddof=1))})
    return pd.DataFrame(rows)


def _moving_job(args):
    name, t, m, size, step, seed = args
    w = moving(t, m, size, step, np.random.default_rng(seed))
    w["series"], w["size"], w["step"] = name, size, step
    b = boot(m, "mode", np.random.default_rng([*seed, 99]))
    w["bulk_mc"], w["bulk_sd"] = float(np.nanmean(b)), float(np.nanstd(b, ddof=1))
    return w


def isc_mb() -> pd.DataFrame:
    from .audit import load
    from .historical import in_band
    isc = in_band(load("isc"))
    isc = isc[(isc["mag_type"] == "mb") & isc["magnitude"].notna() & (isc["year"] <= 2024)]
    return isc


def mc_time(pool) -> None:
    cat = catalogue()
    t = decimal_year(cat["time"])
    m = cat["mag_analysis"].to_numpy(float)
    na = ~cat["aftershock_window"].astype(bool).to_numpy()
    isc = isc_mb()
    ti = decimal_year(isc["origin_time_utc"])
    jobs = [("ISC mb 1970–2024", ti, isc["magnitude"].to_numpy(float), 200, 50, [SEED, 9, 0]),
            ("NCS 1999–2024", t, m, 1000, 250, [SEED, 9, 1]),
            ("NCS 1999–2024", t, m, 200, 50, [SEED, 9, 2]),
            ("NCS 1999–2024, aftershock windows removed", t[na], m[na], 200, 50, [SEED, 9, 3])]
    lon = cat["lon"].to_numpy(float)
    for k, (name, lo, hi) in enumerate(SECTORS):
        s = (lon >= lo) & (lon < hi)
        jobs.append((f"NCS {name}", t[s], m[s], 150, 50, [SEED, 9, 10 + k]))
    w = pd.concat(list(pool.map(_moving_job, jobs)), ignore_index=True)
    TAB.mkdir(parents=True, exist_ok=True)
    w.to_csv(TAB / "mc_time_windows.csv", index=False)

    rows = []
    for (name, size), x in w.groupby(["series", "size"], sort=False):
        r = {"series": name, "window": size, "step": int(x["step"].iloc[0]), "windows": len(x),
             "bulk_mc": x["bulk_mc"].iloc[0], "bulk_sd": x["bulk_sd"].iloc[0], "min": x["mc"].min(),
             "median": x["mc"].median(), "max": x["mc"].max(), "t_of_max": x.loc[x["mc"].idxmax(), "t_mid"]}
        for ms, date in MAINSHOCKS:
            ty = decimal_year(pd.Series([pd.Timestamp(date, tz="UTC")]))[0]
            before = x[x["t_end"] < ty]["mc"].tail(5)
            after = x[(x["t_start"] <= ty + 0.5) & (x["t_end"] >= ty)]
            r[f"{ms}: before (median of last 5 windows)"] = before.median() if len(before) else np.nan
            r[f"{ms}: max of windows spanning 0–6 months after"] = after["mc"].max() if len(after) else np.nan
        rows.append(r)
    table(pd.DataFrame(rows), "mc_time_summary")

    plt = plt_()
    fig, axs = plt.subplots(3, 1, figsize=(12, 10.5))
    panels = [(axs[0], [("ISC mb 1970–2024", 200, "k", "ISC mb, window 200 events, step 50")], (1970, 2025),
               "(a) International catalogue (ISC mb), study band"),
              (axs[1], [("NCS 1999–2024", 1000, "k", "NCS, window 1000 events, step 250")], (1999, 2025),
               "(b) NCS analysis catalogue, large windows"),
              (axs[2], [("NCS 1999–2024", 200, "k", "NCS, window 200 events, step 50"),
                        ("NCS 1999–2024, aftershock windows removed", 200, "#d94801",
                         "same, aftershock windows removed")], (1999, 2025),
               "(c) NCS analysis catalogue, small windows")]
    for ax, series, xlim, title in panels:
        for name, size, col, lab in series:
            x = w[(w["series"] == name) & (w["size"] == size)]
            ax.plot(x["t_mid"], x["mc"], "-", c=col, lw=1.4, label=f"{lab}: mean Mc")
            ax.plot(x["t_mid"], x["mc"] + Z99 * x["sd"], "--", c=col, lw=0.7)
            ax.plot(x["t_mid"], x["mc"] - Z99 * x["sd"], "--", c=col, lw=0.7, label="99% bounds" if col == "k" else None)
            if col == "k":
                bm, bs = x["bulk_mc"].iloc[0], x["bulk_sd"].iloc[0]
                ax.axhline(bm, c="#2171b5", lw=1.2, label=f"bulk Mc {bm:.2f} (all events)")
                ax.axhspan(bm - Z99 * bs, bm + Z99 * bs, color="#2171b5", alpha=0.12, lw=0)
        for ms, date in MAINSHOCKS:
            ty = decimal_year(pd.Series([pd.Timestamp(date, tz="UTC")]))[0]
            ax.axvline(ty, c="#a50f15", lw=1, ls="-.")
            ax.text(ty, 0.03, " " + ms, transform=ax.get_xaxis_transform(), va="bottom", fontsize=7.5, color="#a50f15")
        for yb in (2011, 2020):
            ax.axvline(yb, c="0.6", lw=0.8, ls=":")
        if xlim[0] < 1999:
            ax.axvline(1999, c="0.6", lw=0.8, ls=":")
        ax.set_xlim(*xlim)
        ax.set_ylabel("Mc (MAXC, bootstrap mean)")
        ax.set_title(title, loc="left")
        ax.legend(fontsize=7, loc="upper left", ncol=2)
    axs[2].set_xlabel("time (median origin time of the events in each window)")
    fig.tight_layout()
    save(fig, "mc_time")

    fig, ax = plt.subplots(figsize=(12, 3.8))
    for (name, _, _), col in zip(SECTORS, ["#2171b5", "#cb181d", "#31a354"]):
        x = w[w["series"] == f"NCS {name}"]
        ax.plot(x["t_mid"], x["mc"], "-", c=col, lw=1.4, label=f"{name}: {x['size'].iloc[0]}-event windows")
        ax.fill_between(x["t_mid"], x["mc"] - Z99 * x["sd"], x["mc"] + Z99 * x["sd"], color=col, alpha=0.12, lw=0)
    for ms, date in MAINSHOCKS:
        ty = decimal_year(pd.Series([pd.Timestamp(date, tz="UTC")]))[0]
        ax.axvline(ty, c="#a50f15", lw=1, ls="-.")
        ax.text(ty, 0.03, " " + ms, transform=ax.get_xaxis_transform(), va="bottom", fontsize=7.5, color="#a50f15")
    for yb in (2011, 2020):
        ax.axvline(yb, c="0.6", lw=0.8, ls=":")
    ax.set_xlim(1999, 2025)
    ax.set_ylabel("Mc (MAXC)")
    ax.set_xlabel("time")
    ax.legend(fontsize=7.5, loc="upper left")
    ax.set_title("Mc versus time per arc sector (shaded: 99% bounds), NCS analysis catalogue", loc="left")
    save(fig, "mc_time_sectors")


# ================================================================== Fig. A1: bootstrap reliability
OK_PARAMS = {"b": 1.0, "mu": 2.0, "sigma": 0.2, "m0": 0.5, "pop": 2_000_000}
SIZES = [4, 5, 10, 20, 50, 100, 200, 500, 1000, 2000]


def ok_population(rng) -> np.ndarray:
    """Ogata & Katsura (1993): Gutenberg-Richter (b) thinned by a cumulative-normal detection q(M|mu, sigma);
    magnitudes rounded to 0.1 as in catalogues."""
    p = OK_PARAMS
    m = p["m0"] + rng.exponential(1 / (p["b"] * np.log(10)), p["pop"])
    keep = rng.random(m.size) < stats.norm.cdf(m, p["mu"], p["sigma"])
    return np.round(m[keep], 1)


def _a1_job(args):
    n, ns, nsamp, seed, pop, true = args
    rng = np.random.default_rng(seed)
    eps, sds, errs = [], [], []
    for _ in range(nsamp):
        s = rng.choice(pop, n, replace=False)
        b = boot(s, "mode", rng, ns)
        est, sd = float(np.nanmean(b)), float(np.nanstd(b, ddof=1))
        err = abs(est - true)
        eps.append(0.0 if err < 1e-9 else (np.inf if sd == 0 else err / sd))
        sds.append(sd)
        errs.append(err)
    return n, ns, eps, sds, errs


def bootstrap_reliability(pool) -> None:
    rng = np.random.default_rng([SEED, 11])
    pop = ok_population(rng)
    true = mc_val(pop, "mode")
    jobs = []
    for n in SIZES:
        for ns, nsamp in ((200, 500), (1000, 200)):
            for c in range(0, nsamp, 50):
                jobs.append((n, ns, 50, [SEED, 11, n, ns, c], pop, true))
    res = list(pool.map(_a1_job, jobs))
    rows = []
    for (n, ns) in sorted({(r[0], r[1]) for r in res}):
        eps = np.concatenate([r[2] for r in res if r[0] == n and r[1] == ns])
        sds = np.concatenate([r[3] for r in res if r[0] == n and r[1] == ns])
        errs = np.concatenate([r[4] for r in res if r[0] == n and r[1] == ns])
        q = {f"p{int(p * 100)}": float(np.quantile(eps, p, method="inverted_cdf")) for p in (0.68, 0.95, 0.99)}
        rows.append({"n": n, "Ns": ns, "samples": len(eps), **q, "median_sigma0": float(np.median(sds)),
                     "share_sigma0_zero": float((sds == 0).mean()), "rms_error": float(np.sqrt(np.mean(errs**2))),
                     "share_err_within_1sigma": float((eps <= 1).mean()), "true_mc": true, **OK_PARAMS,
                     "population": len(pop)})
    t = table(pd.DataFrame(rows), "bootstrap_reliability")

    plt = plt_()
    fig, ax = plt.subplots(figsize=(7.5, 4.4))
    for p, mk, ref in (("p68", "o", 1), ("p95", "s", 2), ("p99", "^", 3)):
        for ns, col in ((200, "k"), (1000, "0.6")):
            x = t[t["Ns"] == ns]
            y = np.where(np.isinf(x[p]), np.nan, x[p])
            ax.plot(x["n"], y, mk + "-", c=col, ms=5, lw=1,
                    label=f"{p[1:]}% percentile, Ns = {ns}" if True else None)
        ax.axhline(ref, c="0.8", lw=0.8, ls="--")
    ax.set_xscale("log")
    ax.set_xlabel("sample size n")
    ax.set_ylabel("percentile of ε = |Mc estimate − true Mc| / σ0")
    ax.set_title(f"SYNTHETIC (Ogata–Katsura, b = 1, μ = 2.0, σ = 0.2): true Mc (MAXC) = {true:.1f}", loc="left")
    ax.legend(fontsize=7, ncol=2)
    save(fig, "bootstrap_reliability")


# ================================================================== day versus night
def day_night(pool=None) -> None:
    rng = np.random.default_rng([SEED, 12])
    cat = catalogue()
    t = cat["time"]
    hour = (t.dt.hour + t.dt.minute / 60 + cat["lon"] / 15) % 24      # local solar time
    cat = cat.assign(local_hour=hour, day=(hour >= 6) & (hour < 18))
    rows = []
    for name, d in [("1999-2024", cat)] + [(ep, cat[cat["epoch"] == ep]) for ep in EPOCHS]:
        r = {"period": name, "n_day": int(d["day"].sum()), "n_night": int((~d["day"]).sum())}
        for tag, sub in (("day", d[d["day"]]), ("night", d[~d["day"]])):
            m = sub["mag_analysis"].to_numpy(float)
            for meth, mt in (("mode", "maxc"), ("mbass", "mbass")):
                b = boot(m, meth, rng)
                r[f"{mt}_{tag}"], r[f"{mt}_{tag}_sd"] = float(np.nanmean(b)), float(np.nanstd(b, ddof=1))
        r["maxc_day_minus_night"] = r["maxc_day"] - r["maxc_night"]
        r["maxc_diff_sd"] = float(np.hypot(r["maxc_day_sd"], r["maxc_night_sd"]))
        r["mbass_day_minus_night"] = r["mbass_day"] - r["mbass_night"]
        rows.append(r)
    table(pd.DataFrame(rows), "day_night")
    mb = np.arange(1.0, 5.01, 0.2)
    cat["mbin"] = pd.cut(cat["mag_analysis"], mb, right=False, labels=np.round(mb[:-1] + 0.1, 1))
    g = cat.groupby(["mbin", "day"], observed=True).size().unstack(fill_value=0)
    g = g[(g.get(True, 0) >= 5) & (g.get(False, 0) >= 5)]
    ratio = pd.DataFrame({"m": g.index.astype(float), "n_day": g[True], "n_night": g[False]})
    ratio["night_day_ratio"] = ratio["n_night"] / ratio["n_day"]
    ratio["err"] = ratio["night_day_ratio"] * np.sqrt(1 / ratio["n_night"] + 1 / ratio["n_day"])
    table(ratio.reset_index(drop=True), "night_day_ratio")

    plt = plt_()
    fig, axs = plt.subplots(1, 3, figsize=(16, 4.0))
    hb = np.arange(0, 25, 1)
    for lab, sel, col in (("M < 2.5", cat["mag_analysis"] < 2.5, "#cb181d"), ("M ≥ 3.5", cat["mag_analysis"] >= 3.5, "#2171b5")):
        h, _ = np.histogram(cat.loc[sel, "local_hour"], hb)
        axs[0].step(hb[:-1], h / h.mean(), where="post", c=col, lw=1.4, label=f"{lab} ({sel.sum():,} events)")
    axs[0].axvspan(6, 18, color="#ffffb2", alpha=0.5, lw=0, label="day (06–18 h)")
    axs[0].axhline(1, c="0.6", lw=0.8)
    axs[0].set_xlabel("local solar hour")
    axs[0].set_ylabel("events per hour / mean")
    axs[0].set_title("(a) Events by hour of day, 1999–2024", loc="left")
    axs[0].legend(fontsize=7)
    axs[1].errorbar(ratio["m"], ratio["night_day_ratio"], yerr=ratio["err"], fmt="o", c="k", ms=4, capsize=2)
    axs[1].axhline(1, c="0.6", lw=0.8)
    axs[1].set_xlabel("magnitude (0.2 bins)")
    axs[1].set_ylabel("night / day number of events")
    axs[1].set_title("(b) Night-to-day ratio by magnitude", loc="left")
    t = pd.DataFrame(rows)
    x = np.arange(len(t))
    axs[2].errorbar(x - 0.08, t["maxc_day"], yerr=t["maxc_day_sd"], fmt="o", c="#d94801", capsize=3, label="day")
    axs[2].errorbar(x + 0.08, t["maxc_night"], yerr=t["maxc_night_sd"], fmt="s", c="#08306b", capsize=3, label="night")
    axs[2].set_xticks(x)
    axs[2].set_xticklabels(t["period"])
    axs[2].set_ylabel("Mc (MAXC ± bootstrap SD)")
    axs[2].set_title("(c) Mc of day and night events", loc="left")
    axs[2].legend(fontsize=7)
    fig.tight_layout()
    save(fig, "day_night")


# ================================================================== virtual stations
def virtual_stations(pool=None, n_new: int = 5, ep: str = "2020-2024") -> None:
    pri = baseline_priors()
    p = pri[(pri["epoch"] == ep) & (pri["support"] == "calibrated")].iloc[0].to_dict()
    g = band_grid(S)
    glon, glat = g["lon"].to_numpy(float), g["lat"].to_numpy(float)
    st = stations_of(ep)
    D = np.array([dist_km(lo, la, glon, glat, DIST) for lo, la in zip(st["lon"], st["lat"])]).T  # cells x stations
    near = np.sort(D, axis=1)[:, :4]
    cat = catalogue()
    active = np.array([(dist_km(lo, la, cat["lon"].to_numpy(float), cat["lat"].to_numpy(float), DIST) <= 25).any()
                       for lo, la in zip(glon, glat)])
    half = lambda x: np.isclose(np.round(x * 2), x * 2)  # noqa: E731  (0.5-degree lattice)
    cand = g[half(g["lon"]) & half(g["lat"])].reset_index(drop=True)
    # a new site must be at least MIN_SEP km from every existing and every already chosen station
    sep = np.array([dist_km(lo, la, st["lon"].to_numpy(float), st["lat"].to_numpy(float), DIST).min()
                    for lo, la in zip(cand["lon"], cand["lat"])])
    cand = cand[sep >= MIN_SEP].reset_index(drop=True)
    C = np.array([dist_km(lo, la, glon, glat, DIST) for lo, la in zip(cand["lon"], cand["lat"])])  # cand x cells
    allowed = np.ones(len(cand), bool)
    before = mc_pred_from(p, near[:, 3])
    rows = [{"step": 0, "lon": np.nan, "lat": np.nan, "mean_pred_active": before[active].mean(),
             "share_active_le_3.0": (before[active] <= 3.0).mean(), "mean_pred_all": before.mean()}]
    chosen = []
    for k in range(1, n_new + 1):
        d3, d4 = near[:, 2], near[:, 3]
        new4 = np.where(C < d3, d3, np.minimum(C, d4))          # 4th-nearest after adding each candidate
        score = np.where(allowed, mc_pred_from(p, new4)[:, active].mean(axis=1), np.inf)
        best = int(np.argmin(score))
        allowed &= dist_km(cand.loc[best, "lon"], cand.loc[best, "lat"], cand["lon"].to_numpy(float),
                           cand["lat"].to_numpy(float), DIST) >= MIN_SEP
        near = np.sort(np.column_stack([near, C[best]]), axis=1)[:, :4]
        after = mc_pred_from(p, near[:, 3])
        chosen.append(best)
        rows.append({"step": k, "lon": cand.loc[best, "lon"], "lat": cand.loc[best, "lat"],
                     "mean_pred_active": after[active].mean(), "share_active_le_3.0": (after[active] <= 3.0).mean(),
                     "mean_pred_all": after.mean()})
    t = table(pd.DataFrame(rows), "virtual_stations")
    out = g.assign(before=before, after=after, change=after - before, active=active)
    out.to_csv(TAB / "virtual_stations_cells.csv", index=False)

    plt = plt_()
    cmap, norm = mc_norm(plt)
    from matplotlib.colors import BoundaryNorm
    dl = np.arange(-1.0, 0.01, 0.125)
    dcmap = plt.get_cmap("Blues_r", len(dl) - 1)
    dnorm = BoundaryNorm(dl, dcmap.N)
    fig, axs = plt.subplots(1, 3, figsize=(18, 3.6))
    im = map_panel(axs[0], out, "before", cmap, norm, contours=True)
    frame(axs[0], st, f"(a) prior Mc, {ep} network ({len(st)} stations)")
    map_panel(axs[1], out, "after", cmap, norm, contours=True)
    frame(axs[1], st, f"(b) with {n_new} virtual stations (stars, in order of choice)")
    im2 = map_panel(axs[2], out, "change", dcmap, dnorm)
    frame(axs[2], None, "(c) change in prior Mc")
    for ax in axs[1:]:
        ax.scatter(t["lon"][1:], t["lat"][1:], marker="*", s=120, c="#fdd0a2", ec="k", lw=0.7, zorder=6)
        for _, r in t[1:].iterrows():
            ax.text(r["lon"] + 0.25, r["lat"] + 0.15, str(int(r["step"])), fontsize=8, weight="bold", zorder=7)
    fig.colorbar(im, ax=axs[:2].tolist(), shrink=0.85, label="prior Mc (contours 2.5, 3.0)")
    fig.colorbar(im2, ax=axs[2], shrink=0.85, label="ΔMc")
    save(fig, "virtual_stations")


# ================================================================== driver
PARTS = {"fmd": fmd_bvalue, "fixed": fixed_radius, "fixedplot": fixed_radius_plot, "highres": highres, "iterate": iterate, "six": six_panels,
         "consistency": consistency, "time": mc_time, "bootstrap": bootstrap_reliability, "daynight": day_night,
         "virtual": virtual_stations}


def main(names: list[str]) -> None:
    names = names or list(PARTS)
    unknown = set(names) - set(PARTS)
    if unknown:
        sys.exit(f"unknown part(s) {sorted(unknown)}; choose from {list(PARTS)}")
    OUT.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=os.cpu_count()) as pool:
        for n in names:
            print(f"== {n}", flush=True)
            PARTS[n](pool)
    prev = OUT / "manifest.json"
    if prev.exists():  # parts run separately accumulate in one manifest
        done = json.loads(prev.read_text())["config"].get("parts", [])
        names = [n for n in PARTS if n in set(done) | set(names)]
    write_manifest(OUT, [PROCESSED / "analysis_catalog.csv", PROCESSED / "stations_by_epoch.csv",
                         PROCESSED / "region_band.geojson", PROCESSED / "events_isc.csv",
                         baseline_dir() / "cells.csv", baseline_dir() / "priors.csv",
                         CONFIG / "bmc_baseline.yaml", CONFIG / "study.yaml"],
                   {"parts": names, "baseline_run": baseline_dir().name, "seed": SEED, "n_bootstrap": NBOOT,
                    "radii_km": RADII, "nmin_fixed": NMIN_FIX, "contours": CONTOURS, "ok_params": OK_PARAMS,
                    "sizes": SIZES, "nchunk": NCHUNK})


if __name__ == "__main__":
    main(sys.argv[1:])
