"""Compare sensitivity experiments with the baseline, and make the annotated baseline map.

Data weight per cell (from the Gaussian posterior): w = sigma_pred^2 / (sigma_pred^2 + sigma_obs^2),
the share of the posterior mean that comes from the observation (0 = prior only).

Run:  python -m topic12.sensitivity [support]
Writes outputs/sensitivity/ (summary.csv, figures).
"""

from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

from .paths import OUTPUTS, load_config
from .provenance import write_manifest

OUT = OUTPUTS / "sensitivity"


SHARED_INPUTS = ("analysis_catalog.csv", "stations_by_epoch.csv", "region_band.geojson")


def _input_hashes(run_dir) -> dict[str, str]:
    m = json.loads((run_dir / "manifest.json").read_text())
    return {p["path"].rsplit("/", 1)[-1]: p["sha256"] for p in m["inputs"]}


def latest_runs() -> dict[str, str]:
    """Newest complete run per experiment, keeping only runs made from the same data as the newest
    baseline (identical SHA-256 of the analysis catalogue, station list and region)."""
    runs = {}
    for d in sorted((OUTPUTS / "runs").glob("*_bmc_*")):
        if (d / "cells.csv").exists() and (d / "manifest.json").exists():
            runs[d.name.split("_bmc_", 1)[1]] = d.name   # later run of the same name wins
    if "baseline" not in runs:
        raise RuntimeError("no complete baseline run")
    ref = _input_hashes(OUTPUTS / "runs" / runs["baseline"])
    ok = {}
    for name, rid in runs.items():
        h = _input_hashes(OUTPUTS / "runs" / rid)
        if all(h.get(k) == ref.get(k) for k in SHARED_INPUTS):
            ok[name] = rid
        else:
            print(f"WARNING: {rid} was made from different inputs than the baseline; excluded")
    return ok


def data_weight(c: pd.DataFrame) -> pd.Series:
    w = c["sigma_pred"] ** 2 / (c["sigma_pred"] ** 2 + c["sigma_obs"] ** 2)
    return w.where(~c["prior_only"], 0.0)


def compare(support: str) -> pd.DataFrame:
    runs = latest_runs()
    base = pd.read_csv(OUTPUTS / "runs" / runs["baseline"] / "cells.csv")
    base = base[base["support"] == support]
    key = ["epoch", "lon_r", "lat_r"]
    base = base.assign(lon_r=base["lon"].round(2), lat_r=base["lat"].round(2))
    rows = []
    for name, rid in runs.items():
        c = pd.read_csv(OUTPUTS / "runs" / rid / "cells.csv")
        c = c[c["support"] == support].assign(lon_r=lambda x: x["lon"].round(2), lat_r=lambda x: x["lat"].round(2))
        c["w"] = data_weight(c)
        pri = pd.read_csv(OUTPUTS / "runs" / rid / "priors.csv")
        m = c.merge(base[key + ["mc_post", "mc_obs"]], on=key, suffixes=("", "_base"))
        for ep, g in m.groupby("epoch"):
            ge = c[c["epoch"] == ep]
            p = pri[(pri["epoch"] == ep) & (pri["support"] == support)].iloc[0]
            dpost = g["mc_post"] - g["mc_post_base"]
            dobs = (g["mc_obs"] - g["mc_obs_base"]).dropna()
            rows.append({"experiment": name, "run_id": rid, "epoch": ep, "cells": len(ge),
                         "share_cells_obs": ge["mc_obs"].notna().mean(),
                         "share_data_dominated": (ge["w"] >= 0.5).mean(),
                         "median_mc_post": ge["mc_post"].median(), "median_mc_obs": ge["mc_obs"].median(),
                         "prior_sigma": p["sigma"], "prior_fallback": p["fallback"] if isinstance(p["fallback"], str) else "",
                         "post_diff_mean": dpost.mean(), "post_diff_mad": dpost.abs().mean(),
                         "share_post_diff_gt_0.2": (dpost.abs() > 0.2).mean(),
                         "obs_diff_mean": dobs.mean() if len(dobs) else np.nan, "n_common_obs": len(dobs)})
    return pd.DataFrame(rows)


def annotated_map(support: str, figdir) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap

    from .bmc_figures import _base
    from .paths import PROCESSED

    runs = latest_runs()
    c = pd.read_csv(OUTPUTS / "runs" / runs["baseline"] / "cells.csv")
    c = c[c["support"] == support].copy()
    c["w"] = data_weight(c)
    st = pd.read_csv(PROCESSED / "stations_by_epoch.csv")
    epochs = sorted(c["epoch"].unique())
    fig, axs = plt.subplots(len(epochs), 3, figsize=(18, 3.4 * len(epochs)), squeeze=False)
    cls_cmap = ListedColormap(["#d9d9d9", "#fdae6b", "#3182bd"])
    for i, ep in enumerate(epochs):
        e = c[c["epoch"] == ep]
        sts = st[st["epoch"] == ep]
        im = axs[i, 0].scatter(e["lon"], e["lat"], c=e["mc_post"], s=4, marker="s", cmap="viridis",
                               vmin=2.0, vmax=4.5, lw=0)
        _base(axs[i, 0], sts)
        fig.colorbar(im, ax=axs[i, 0], shrink=0.75, label="Mc")
        axs[i, 0].set_title(f"{ep}: posterior Mc", fontsize=9)
        cls = np.select([e["w"] == 0, e["w"] < 0.5], [0, 1], 2)
        im = axs[i, 1].scatter(e["lon"], e["lat"], c=cls, s=4, marker="s", cmap=cls_cmap, vmin=-0.5, vmax=2.5, lw=0)
        _base(axs[i, 1], sts)
        cb = fig.colorbar(im, ax=axs[i, 1], shrink=0.75, ticks=[0, 1, 2])
        cb.ax.set_yticklabels(["prior only", "prior-dominated", "data-dominated"], fontsize=7)
        axs[i, 1].set_title(f"{ep}: what the posterior rests on", fontsize=9)
        lo = e["mc_post"] - 1.96 * e["sigma_post"]
        hi = e["mc_post"] + 1.96 * e["sigma_post"]
        im = axs[i, 2].scatter(e["lon"], e["lat"], c=hi - lo, s=4, marker="s", cmap="magma_r", vmin=0, vmax=1.5, lw=0)
        _base(axs[i, 2], sts)
        fig.colorbar(im, ax=axs[i, 2], shrink=0.75, label="95% interval width")
        axs[i, 2].set_title(f"{ep}: width of the 95% interval (posterior)", fontsize=9)
    fig.suptitle(f"Baseline BMC ({runs['baseline']}, prior support {support}). Real data. Interval widths "
                 "reflect sampling only and are too narrow (see validation).", fontsize=10)
    fig.tight_layout()
    fig.savefig(figdir / f"baseline_annotated_{support}.png", dpi=130)
    plt.close(fig)


def main(support: str | None = None) -> None:
    support = support or load_config("bmc_baseline")["prior_support"]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "figures").mkdir(exist_ok=True)
    s = compare(support)
    s.to_csv(OUT / f"summary_{support}.csv", index=False)
    annotated_map(support, OUT / "figures")
    runs = latest_runs()
    write_manifest(OUT, [OUTPUTS / "runs" / r / "cells.csv" for r in runs.values()],
                   {"support": support, "runs": runs})
    (OUT / "runs_used.json").write_text(json.dumps(runs, indent=2))
    pd.set_option("display.width", 220)
    print(s.drop(columns=["run_id"]).round(3).to_string())


if __name__ == "__main__":
    main(*sys.argv[1:])
