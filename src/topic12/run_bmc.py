"""Run BMC on the Himalayan analysis catalogue, per epoch, for the baseline or a sensitivity experiment.

For each epoch: observed Mc map (mc_geogr, adaptive radius from the Taiwan prior, as in rseismNet),
then three priors on the same observations - Taiwan default, calibrated (Taiwan shape, shifted to the
data), and fitted to the data - each combined with the observations (bmc_bayes).

Output: outputs/runs/<run_id>/cells.csv (one row per cell, epoch and prior support),
        priors.csv, manifest.json
Run:  python -m topic12.run_bmc [experiment ...]      (no argument = baseline; "all" = everything)
"""

from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from .bmc import bmc_bayes, bmc_prior, make_grid, mc_geogr, mc_pred_from
from .paths import CONFIG, OUTPUTS, PROCESSED, grid_box, load_config
from .provenance import new_run_id, write_manifest
from .region import in_study_region

SUPPORTS = ("default", "calibrated", "data")


def settings(name: str) -> dict:
    base = load_config("bmc_baseline")
    s = {k: base[k] for k in ("seed", "mc_method", "mapping", "mbin", "dbin_deg", "kth", "n_bootstrap",
                               "nmin", "dist_calc")}
    s.update(drop_aftershocks=False, magnitude_column="mag_analysis", station_set="selected",
             band_km=load_config("study")["region"]["band_km"],
             epochs=load_config("study")["periods"]["bmc_epochs"], experiment=name)
    if name != "baseline":
        exps = load_config("experiments")["sensitivity"]
        if name not in exps:
            raise ValueError(f"unknown experiment {name!r}; defined: {', '.join(exps)}")
        exp = {k: v for k, v in exps[name].items() if k != "description"}
        unknown = sorted(set(exp) - set(s))
        if unknown:  # a misspelt key would otherwise be ignored silently
            raise ValueError(f"experiment {name!r} sets unknown keys {unknown}; allowed: {sorted(s)}")
        s.update(exp)
    return s


def band_grid(s: dict) -> pd.DataFrame:
    g = make_grid(grid_box(), s["dbin_deg"])
    keep = in_study_region(g["lon"].to_numpy(), g["lat"].to_numpy(), s["band_km"]["south"], s["band_km"]["north"])
    return g[keep].reset_index(drop=True)


def stations_for(epoch: str, s: dict) -> pd.DataFrame:
    if s["station_set"] == "selected":
        st = pd.read_csv(PROCESSED / "stations_by_epoch.csv")
        return st[st["epoch"] == epoch][["code", "lon", "lat"]]
    st = pd.read_csv(OUTPUTS / "audit_stations" / "tables" / "stations_by_epoch.csv")
    return st[(st["epoch"] == epoch) & (st["source"] == "picks")][["code", "lon", "lat"]]


def run_epoch(args) -> tuple[pd.DataFrame, pd.DataFrame]:
    (a, b), s = args
    epoch = f"{a}-{b}"
    cat = pd.read_csv(PROCESSED / "analysis_catalog.csv")
    cat = cat[cat["epoch"] == epoch]
    if s["drop_aftershocks"]:
        cat = cat[~cat["aftershock_window"]]
    seism = pd.DataFrame({"lon": cat["lon"], "lat": cat["lat"], "m": cat[s["magnitude_column"]]}).dropna()
    st = stations_for(epoch, s)
    rng = np.random.default_rng([s["seed"], a])
    obs = mc_geogr(seism, s["mc_method"], s["mapping"], mbin=s["mbin"], dbin=s["dbin_deg"], nmin=s["nmin"],
                   stations=st, kth=s["kth"], dist_calc=s["dist_calc"], n_bootstrap=s["n_bootstrap"],
                   rng=rng, grid=band_grid(s))
    cells, priors = [], []
    for sup in SUPPORTS:
        params, data = bmc_prior(obs, st, kth=s["kth"], support=sup, dist_calc=s["dist_calc"])
        mp = mc_pred_from(params, data["d_kth"])
        res = bmc_bayes(obs, mp, np.full(len(obs), params["sigma"]))
        res["support"] = sup
        res["epoch"] = epoch
        cells.append(res)
        resid = obs["mc_obs"] - mp
        priors.append({"epoch": epoch, "support": sup, "n_events": len(seism), "n_stations": len(st),
                       "n_cells": len(obs), "n_cells_obs": int(obs["mc_obs"].notna().sum()),
                       "resid_mean": float(np.nanmean(resid)), "resid_sd": float(np.nanstd(resid, ddof=1)),
                       **{k: params.get(k) for k in ("c1", "c2", "c3", "sigma", "n_fit", "fallback")}})
    return pd.concat(cells, ignore_index=True), pd.DataFrame(priors)


def run(name: str) -> str:
    s = settings(name)
    run_id = new_run_id(f"bmc_{name}")
    out = OUTPUTS / "runs" / run_id
    out.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=len(s["epochs"])) as ex:
        res = list(ex.map(run_epoch, [(tuple(e), s) for e in s["epochs"]]))
    cells = pd.concat([r[0] for r in res], ignore_index=True)
    priors = pd.concat([r[1] for r in res], ignore_index=True)
    cells.to_csv(out / "cells.csv", index=False)
    priors.to_csv(out / "priors.csv", index=False)
    write_manifest(out, [PROCESSED / "analysis_catalog.csv", PROCESSED / "stations_by_epoch.csv",
                         PROCESSED / "region_band.geojson", CONFIG / "bmc_baseline.yaml",
                         CONFIG / "experiments.yaml", CONFIG / "study.yaml"], s)
    print(f"{run_id}\n{priors.round(3).to_string()}", flush=True)
    return run_id


if __name__ == "__main__":
    names = sys.argv[1:] or ["baseline"]
    if names == ["all"]:
        names = ["baseline", *load_config("experiments")["sensitivity"]]
    for n in names:
        run(n)
