"""Worked example of BMC for one real grid cell of a run: recompute it from the catalogue and plot it.

Uses the project's own functions (topic12.fmd.mc_val / r_density, topic12.bmc.dist_km) on the
analysis catalogue, then compares the recomputed values with the run's cells.csv.
Run: .venv/bin/python tools/make_cell_example.py <run_id> <lon> <lat> <epoch>
Writes outputs/cell_example/cell_<lon>_<lat>_<epoch>.png and .json.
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

run_id, lon, lat, epoch = sys.argv[1], float(sys.argv[2]), float(sys.argv[3]), sys.argv[4]
cells = pd.read_csv(ROOT / "outputs" / "runs" / run_id / "cells.csv")
c = cells[(cells.support == "calibrated") & (cells.epoch == epoch)
          & np.isclose(cells.lon, lon) & np.isclose(cells.lat, lat)].iloc[0]

cat = pd.read_csv(ROOT / "data" / "processed" / "analysis_catalog.csv")
cat = cat[cat.epoch == epoch]
r = dist_km(lon, lat, cat["lon"].to_numpy(float), cat["lat"].to_numpy(float), "haversine")
m = cat.loc[r <= c.radius_km, "mag_analysis"].to_numpy(float)
assert len(m) == int(c.n_events), (len(m), c.n_events)

mc_full = mc_val(m, "mode", 0.1)
rng = np.random.default_rng(1)
boots = np.array([mc_val(rng.choice(m, m.size, replace=True), "mode", 0.1) for _ in range(200)])
w = c.sigma_pred**2 / (c.sigma_pred**2 + c.sigma_obs**2)

BLUE, RED, GREY, SUB = "#1A218D", "#B81400", "#9AA1B0", "#6B8EA8"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11})
fig, ax = plt.subplots(1, 3, figsize=(15, 4.3))

xs, ys = r_density(m, m.min() - 1, m.max() + 1)
ax[0].hist(m, bins=np.arange(m.min() - 0.05, m.max() + 0.1, 0.1), color="#DDE3F5", edgecolor=SUB)
ax[0].set_ylim(0, None)
ax0b = ax[0].twinx()
ax0b.plot(xs, ys, color=BLUE, lw=2)
ax0b.set_yticks([])
ax0b.set_ylim(0, ys.max() * 1.08)
ax[0].axvline(mc_full, color=RED, ls="--", lw=2)
ax[0].set_title(f"(a) {len(m)} events within R = {c.radius_km:.1f} km\nkernel density peak = {mc_full:.1f}", fontsize=11)
ax[0].set_xlabel("magnitude (ML/MD)")
ax[0].set_ylabel("events per 0.1 bin")

vals, cnts = np.unique(boots, return_counts=True)
ax[1].bar(vals, cnts, width=0.08, color=SUB)
ax[1].axvline(boots.mean(), color=RED, ls="--", lw=2)
ax[1].set_title(f"(b) 200 bootstrap resamples (re-run)\nmean {boots.mean():.2f}, sd {boots.std(ddof=1):.2f}"
                f"  |  run: {c.mc_obs:.1f} ± {c.sigma_obs:.2f}", fontsize=11)
ax[1].set_xlabel("Mc of each resample")
ax[1].set_ylabel("count")

x = np.linspace(1.8, 4.6, 400)
for mu, sd, col, lab in [(c.mc_pred, c.sigma_pred, GREY, f"prior {c.mc_pred:.2f} ± {c.sigma_pred:.2f}  (d4 = {c.d_kth:.0f} km)"),
                         (c.mc_obs, c.sigma_obs, SUB, f"observed {c.mc_obs:.2f} ± {c.sigma_obs:.2f}"),
                         (c.mc_post, c.sigma_post, BLUE, f"posterior {c.mc_post:.2f} ± {c.sigma_post:.2f}")]:
    ax[2].plot(x, stats.norm.pdf(x, mu, sd), color=col, lw=2.5, label=lab)
ax[2].set_title(f"(c) Bayesian combination, data weight w = {w:.2f}", fontsize=11)
ax[2].set_xlabel("Mc")
ax[2].set_yticks([])
ax[2].set_ylim(0, None)
ax[2].set_xlim(1.8, 4.6)
ax[2].legend(fontsize=9.5, loc="upper right", frameon=False)
for a in (ax[0], ax[1], ax[2]):
    a.spines[["top", "right"]].set_visible(False)
fig.suptitle(f"One real grid cell: {lon:.1f}°E, {lat:.1f}°N, {epoch} (baseline run {run_id})", fontsize=12)
fig.tight_layout()
OUTDIR = ROOT / "outputs" / "cell_example"
OUTDIR.mkdir(parents=True, exist_ok=True)
stem = f"cell_{lon:.1f}_{lat:.1f}_{epoch}"
out = OUTDIR / f"{stem}.png"
fig.savefig(out, dpi=170)

summary = {"lon": lon, "lat": lat, "epoch": epoch, "n_events": len(m), "radius_km": round(c.radius_km, 1),
           "d4_km": round(c.d_kth, 1), "mc_full_sample": mc_full, "boot_mean_rerun": round(boots.mean(), 2),
           "boot_sd_rerun": round(boots.std(ddof=1), 3), "run_mc_obs": c.mc_obs, "run_sigma_obs": round(c.sigma_obs, 3),
           "mc_pred": round(c.mc_pred, 2), "sigma_pred": round(c.sigma_pred, 3), "mc_post": round(c.mc_post, 2),
           "sigma_post": round(c.sigma_post, 3), "w": round(w, 2)}
(OUTDIR / f"{stem}.json").write_text(json.dumps(summary, indent=1))
print(json.dumps(summary, indent=1))
