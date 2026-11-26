"""Gate E validation of a BMC run (real data has no known true Mc).

1. Out-of-sample prior tests: fit the prior on some cells, predict observed Mc on held-out cells
   (temporal: leave one epoch out; spatial: leave one arc sector out).
2. Residual diagnostics: Gaussianity, spread vs distance, spatial correlation of residuals.
3. FMD checks of selected cells.
4. SYNTHETIC benchmark with a known Mc field (clearly labelled): bias, RMSE, coverage of sigma.

Run:  python -m topic12.validate <run_id>
Writes outputs/runs/<run_id>/validation/.
"""

from __future__ import annotations

import itertools
import sys
import warnings

import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import curve_fit

from .bmc import TAIWAN_PRIOR, bmc_bayes, dist_km, mc_geogr, mc_pred_from
from .fmd import fmd
from .paths import OUTPUTS, PROCESSED
from .run_bmc import band_grid, settings

SECTORS = [(0, 81, "NW"), (81, 88, "Nepal"), (88, 100, "East")]


def _sector(lon):
    return pd.cut(lon, [0, 81, 88, 100], labels=["NW", "Nepal", "East"], right=False).astype(str)


def _fit(d, m, kind: str) -> dict:
    """kind: 'calibrated' (Taiwan k4 shape, shift c3) or 'data' (3-parameter power law).
    Uses the k=4 Taiwan shape: valid for runs with kth=4 (the baseline)."""
    p = dict(TAIWAN_PRIOR[4])
    if kind == "calibrated":
        p["c3"] += np.mean(m - mc_pred_from(p, d))
        p["sigma"] = np.std(m - mc_pred_from(p, d), ddof=1)
        return p
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            popt, _ = curve_fit(lambda x, a, b, c: a * x**b + c, d, m, p0=[1, 0.5, -1], maxfev=10000)
        except RuntimeError:
            popt = [np.nan] * 3
    if not (np.all(np.isfinite(popt)) and popt[0] > 0 and popt[1] > 0):
        return {**_fit(d, m, "calibrated"), "failed": True}
    p = {"c1": popt[0], "c2": popt[1], "c3": popt[2]}
    p["sigma"] = np.std(m - mc_pred_from(p, d), ddof=1)
    return p


def out_of_sample(cells: pd.DataFrame) -> pd.DataFrame:
    c = cells[(cells["support"] == "default") & cells["mc_obs"].notna() & cells["d_kth"].notna()].copy()
    c["sector"] = _sector(c["lon"])
    rows = []
    splits = [("epoch", e) for e in sorted(c["epoch"].unique())] + [("sector", s) for _, _, s in SECTORS]
    bounds = {"NW": [81.0], "Nepal": [81.0, 88.0], "East": [88.0]}
    for by, held in splits:
        test, train = c[c[by] == held], c[c[by] != held]
        if by == "sector":
            # no shared events: drop training cells whose sampling circle reaches into the held-out sector
            km_to_b = np.min([np.abs(train["lon"] - b) * 111.32 * np.cos(np.deg2rad(train["lat"]))
                              for b in bounds[held]], axis=0)
            train = train[km_to_b > train["radius_km"]]
        if len(test) == 0:
            continue
        for kind in ("default", "calibrated", "data"):
            p = dict(TAIWAN_PRIOR[4]) if kind == "default" else _fit(train["d_kth"].to_numpy(),
                                                                     train["mc_obs"].to_numpy(), kind)
            r = test["mc_obs"].to_numpy() - mc_pred_from(p, test["d_kth"].to_numpy())
            rows.append({"held_out": f"{by}={held}", "prior": kind, "n_test": len(test), "n_train": len(train),
                         "fit_failed": bool(p.get("failed", False)), "bias": r.mean(),
                         "rmse": np.sqrt(np.mean(r**2)), "sigma_prior": p["sigma"],
                         "cover_1sigma": np.mean(np.abs(r) <= p["sigma"]),
                         "cover_2sigma": np.mean(np.abs(r) <= 2 * p["sigma"])})
    return pd.DataFrame(rows)


def residual_diagnostics(cells: pd.DataFrame) -> pd.DataFrame:
    rows = []
    c = cells[(cells["support"] == "calibrated") & cells["mc_obs"].notna()]
    for ep, g in c.groupby("epoch"):
        r = (g["mc_obs"] - g["mc_pred"]).to_numpy()
        # spatial correlation: residual correlation between cell pairs at given separations
        rng = np.random.default_rng(1)
        idx = rng.choice(len(g), size=min(1500, len(g)), replace=False)
        lon, lat, rr = g["lon"].to_numpy()[idx], g["lat"].to_numpy()[idx], r[idx]
        corr = {}
        for lo_km, hi_km in ((0, 50), (50, 100), (100, 200), (200, 400)):
            a, b = [], []
            for i in range(len(idx)):
                d = dist_km(lon[i], lat[i], lon, lat, "haversine")
                j = np.nonzero((d > lo_km) & (d <= hi_km))[0]
                a.extend([rr[i]] * len(j))
                b.extend(rr[j])
            corr[f"resid_corr_{lo_km}_{hi_km}km"] = np.corrcoef(a, b)[0, 1] if len(a) > 2 else np.nan
        dk = g["d_kth"].to_numpy()
        sd_by_d = {f"resid_sd_d{lo}_{hi}": np.std(r[(dk >= lo) & (dk < hi)], ddof=1)
                   for lo, hi in ((0, 150), (150, 300), (300, 450), (450, 1000)) if ((dk >= lo) & (dk < hi)).sum() > 10}
        rows.append({"epoch": ep, "n": len(r), "mean": r.mean(), "sd": r.std(ddof=1),
                     "skew": stats.skew(r), "excess_kurtosis": stats.kurtosis(r),
                     "shapiro_p_subsample": stats.shapiro(rng.choice(r, min(500, len(r)), replace=False)).pvalue,
                     **sd_by_d, **corr})
    return pd.DataFrame(rows)


def fmd_checks(cells: pd.DataFrame, figdir) -> pd.DataFrame:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cat = pd.read_csv(PROCESSED / "analysis_catalog.csv")
    c = cells[(cells["support"] == "calibrated") & cells["mc_obs"].notna() & (cells["n_events"] >= 30)]
    picks = []
    for ep in sorted(c["epoch"].unique()):
        g = c[c["epoch"] == ep]
        picks += [g.loc[g["mc_obs"].idxmin()], g.loc[g["mc_obs"].idxmax()],
                  g.iloc[(g["mc_obs"] - g["mc_obs"].median()).abs().argsort().iloc[0]]]
    fig, axs = plt.subplots(3, 3, figsize=(13, 10))
    rows = []
    for ax, p in zip(axs.ravel(), picks):
        e = cat[cat["epoch"] == p["epoch"]]
        d = dist_km(p["lon"], p["lat"], e["lon"].to_numpy(), e["lat"].to_numpy(), "haversine")
        m = e.loc[d <= p["radius_km"], "mag_analysis"].to_numpy()
        f = fmd(m, 0.1)
        ax.semilogy(f["mi"], f["Ni"], "k-", lw=1.2, label="cumulative")
        ax.semilogy(f["mi"], np.where(f["ni"] > 0, f["ni"], np.nan), "o", ms=3, label="per 0.1 bin")
        ax.axvline(p["mc_obs"], color="#cb181d", ls="--", label=f"Mc obs {p['mc_obs']:.1f} ± {p['sigma_obs']:.2f}")
        ax.axvline(p["mc_pred"], color="#2171b5", ls=":", label=f"Mc prior {p['mc_pred']:.2f}")
        ax.set_title(f"{p['epoch']} ({p['lon']:.1f}E, {p['lat']:.1f}N), n={len(m)}, R={p['radius_km']:.0f} km",
                     fontsize=9)
        ax.set_xlabel("magnitude")
        ax.legend(fontsize=7)
        rows.append({k: p[k] for k in ("epoch", "lon", "lat", "n_events", "radius_km", "mc_obs", "sigma_obs",
                                       "mc_pred", "mc_post")})
    fig.suptitle("FMDs of selected cells (lowest, median, highest observed Mc per epoch; cells with >= 30 events). "
                 "Real data.", fontsize=10)
    fig.tight_layout()
    fig.savefig(figdir / "fmd_checks.png", dpi=130)
    plt.close(fig)
    return pd.DataFrame(rows)


def synthetic(run_cells: pd.DataFrame, n_boot: int = 100, seed: int = 20261126) -> tuple[pd.DataFrame, pd.DataFrame]:
    """SYNTHETIC benchmark. NOTE: the true field is built from the calibrated prior's shape, so this
    benchmark favours the calibrated support and must not be used to rank priors (the out-of-sample
    test does that); it measures estimator bias and posterior coverage. Truth: Mc_true(cell) = calibrated 2020-2024 prior of d4 plus a smooth random
    perturbation (40 Gaussian bumps, width 1 deg, amplitudes sd 0.25). Events: at the real 2020-2024
    epicentres resampled 3x with 0.05 deg jitter;
    magnitudes from Gutenberg-Richter (b = 1, M >= 1) thinned by a cumulative-normal detection
    probability centred on Mc_true at the epicentre (width 0.2). Then BMC as in the baseline."""
    rng = np.random.default_rng(seed)
    s = settings("baseline")
    st = pd.read_csv(PROCESSED / "stations_by_epoch.csv")
    st = st[st["epoch"] == "2020-2024"]
    cat = pd.read_csv(PROCESSED / "analysis_catalog.csv")
    cat = cat[cat["epoch"] == "2020-2024"]
    grid = band_grid(s)
    pr = run_cells[(run_cells["support"] == "calibrated") & (run_cells["epoch"] == "2020-2024")]
    pr_params = {"c1": TAIWAN_PRIOR[4]["c1"], "c2": TAIWAN_PRIOR[4]["c2"],
                 "c3": TAIWAN_PRIOR[4]["c3"] + np.nanmean(pr["mc_obs"] - mc_pred_from(TAIWAN_PRIOR[4], pr["d_kth"]))}
    # smooth perturbation: sum of random Gaussian bumps
    cx, cy = rng.uniform(71, 96, 40), rng.uniform(26, 36, 40)
    amp = rng.normal(0, 0.25, 40)

    def mc_true(lon, lat):
        from .bmc import kth_nearest
        d4 = kth_nearest(pd.DataFrame({"lon": lon, "lat": lat}), st, 4, "haversine")
        bump = sum(a * np.exp(-((lon - x) ** 2 + (lat - y) ** 2) / (2 * 1.0**2)) for a, x, y in zip(amp, cx, cy))
        return mc_pred_from(pr_params, d4) + bump

    n_src = len(cat) * 3
    i = rng.integers(0, len(cat), n_src)
    lon = cat["lon"].to_numpy()[i] + rng.normal(0, 0.05, n_src)
    lat = cat["lat"].to_numpy()[i] + rng.normal(0, 0.05, n_src)
    # GR magnitudes above 1.0, b = 1, then detection thinning
    mags = 1.0 + rng.exponential(1 / np.log(10), size=n_src * 20)
    lon, lat = np.repeat(lon, 20), np.repeat(lat, 20)
    mt = mc_true(lon, lat)
    keep = rng.random(len(mags)) < stats.norm.cdf(mags, loc=mt, scale=0.2)
    syn = pd.DataFrame({"lon": lon[keep], "lat": lat[keep], "m": np.round(mags[keep], 1)})
    # match the real event count of the epoch so data density is realistic
    syn = syn.sample(n=min(len(syn), len(cat)), random_state=seed).reset_index(drop=True)

    obs = mc_geogr(syn, "mode", "circle.opt", mbin=0.1, dbin=s["dbin_deg"], nmin=s["nmin"], stations=st,
                   kth=4, dist_calc="haversine", n_bootstrap=n_boot, rng=rng, grid=grid)
    truth50 = mc_true(obs["lon"].to_numpy(), obs["lat"].to_numpy())
    rows = []
    from .bmc import bmc_prior
    # two definitions of the true Mc: 50% and 95% detection probability (width 0.2)
    truths = (("50% detection", truth50), ("95% detection", truth50 + 1.645 * 0.2))
    for (tdef, truth), sup in itertools.product(truths, ("default", "calibrated", "data")):
        params, data = bmc_prior(obs, st, kth=4, support=sup, dist_calc="haversine")
        res = bmc_bayes(obs, mc_pred_from(params, data["d_kth"]), np.full(len(obs), params["sigma"]))
        for lab, est, sig, mask in (
                ("observed (cells with data)", res["mc_obs"], res["sigma_obs"], res["mc_obs"].notna()),
                ("posterior, cells with data", res["mc_post"], res["sigma_post"], ~res["prior_only"]),
                ("posterior, prior-only cells", res["mc_post"], res["sigma_post"], res["prior_only"]),
                ("posterior, all cells", res["mc_post"], res["sigma_post"], np.ones(len(res), bool))):
            e = (est - truth)[mask].to_numpy()
            sg = np.asarray(sig)[np.asarray(mask)]
            rows.append({"truth": tdef, "support": sup, "estimate": lab, "n_cells": int(np.sum(mask)), "bias": np.nanmean(e),
                         "rmse": np.sqrt(np.nanmean(e**2)),
                         "cover_1sigma": np.nanmean(np.abs(e) <= sg), "cover_2sigma": np.nanmean(np.abs(e) <= 2 * sg)})
    obs["mc_true_50"] = truth50
    return pd.DataFrame(rows), obs


def main(run_id: str) -> None:
    rd = OUTPUTS / "runs" / run_id
    out = rd / "validation"
    out.mkdir(exist_ok=True)
    cells = pd.read_csv(rd / "cells.csv")
    oos = out_of_sample(cells)
    oos.to_csv(out / "prior_out_of_sample.csv", index=False)
    rd_ = residual_diagnostics(cells)
    rd_.to_csv(out / "residual_diagnostics.csv", index=False)
    fm = fmd_checks(cells, out)
    fm.to_csv(out / "fmd_check_cells.csv", index=False)
    syn, syn_cells = synthetic(cells)
    syn.to_csv(out / "SYNTHETIC_benchmark.csv", index=False)
    syn_cells.to_csv(out / "SYNTHETIC_benchmark_cells.csv", index=False)
    pd.set_option("display.width", 200)
    print(oos.round(3).to_string())
    print(rd_.round(3).T.to_string())
    print(fm.round(2).to_string())
    print("SYNTHETIC:\n", syn.round(3).to_string())


if __name__ == "__main__":
    main(sys.argv[1])
