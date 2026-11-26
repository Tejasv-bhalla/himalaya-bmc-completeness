"""Figures for one BMC run: maps per epoch and prior diagnostics.

Run:  python -m topic12.bmc_figures <run_id> [support]
Writes outputs/runs/<run_id>/figures/.
"""

from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

from .bmc import mc_pred_from
from .paths import OUTPUTS, PROCESSED, RAW, load_config
from .region import front_segments

EXTENT = (70, 97, 26, 36.5)


def _base(ax, stations=None):
    band = json.load(open(PROCESSED / "region_band.geojson"))["features"][0]["geometry"]["coordinates"][0]
    b = np.asarray(band)
    ax.plot(b[:, 0], b[:, 1], "-", c="0.3", lw=0.6)
    for s in front_segments():
        ax.plot(s["coords"][:, 0], s["coords"][:, 1], "k-", lw=0.9)
    if stations is not None and len(stations):
        ax.scatter(stations["lon"], stations["lat"], marker="^", s=12, c="w", ec="k", lw=0.4, zorder=5)
    ax.set_xlim(EXTENT[0], EXTENT[1])
    ax.set_ylim(EXTENT[2], EXTENT[3])
    ax.set_aspect(1 / np.cos(np.deg2rad(31)))


def maps(cells: pd.DataFrame, support: str, figdir, title_tag: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    st = pd.read_csv(PROCESSED / "stations_by_epoch.csv")
    c = cells[cells["support"] == support]
    epochs = sorted(c["epoch"].unique())
    panels = [("mc_obs", "observed Mc (data only)", "viridis", (2.0, 4.5)),
              ("mc_pred", "prior Mc (station distance)", "viridis", (2.0, 4.5)),
              ("mc_post", "posterior Mc (BMC)", "viridis", (2.0, 4.5)),
              ("sigma_post", "posterior sigma", "magma_r", (0.0, 0.4))]
    fig, axs = plt.subplots(len(epochs), len(panels), figsize=(22, 3.3 * len(epochs)), squeeze=False)
    for i, ep in enumerate(epochs):
        e = c[c["epoch"] == ep]
        for jx, (col, lab, cmap, (vmin, vmax)) in enumerate(panels):
            ax = axs[i, jx]
            im = ax.scatter(e["lon"], e["lat"], c=e[col], s=4, marker="s", cmap=cmap, vmin=vmin, vmax=vmax,
                            lw=0)
            if col == "mc_post":
                po = e[e["prior_only"]]
                ax.scatter(po["lon"], po["lat"], s=1.5, marker=".", c="w", alpha=0.6, lw=0)
            _base(ax, st[st["epoch"] == ep])
            ax.set_title(f"{ep}: {lab}", fontsize=9)
            fig.colorbar(im, ax=ax, shrink=0.75)
    fig.suptitle(f"BMC maps, prior support = {support} ({title_tag}). White dots on posterior: no observation, "
                 f"prior only. Triangles: stations. Real data.", fontsize=11)
    fig.tight_layout()
    fig.savefig(figdir / f"maps_{support}.png", dpi=130)
    plt.close(fig)


def prior_fit(cells: pd.DataFrame, priors: pd.DataFrame, figdir) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    epochs = sorted(cells["epoch"].unique())
    fig, axs = plt.subplots(1, len(epochs), figsize=(16, 4.5), sharey=True)
    d = np.linspace(1, 900, 400)
    for ax, ep in zip(axs, epochs):
        e = cells[(cells["epoch"] == ep) & (cells["support"] == "default")]
        ax.scatter(e["d_kth"], e["mc_obs"], s=2, alpha=0.15, c="0.3", label="cells with observed Mc")
        for sup, col in (("default", "#2171b5"), ("calibrated", "#238b45"), ("data", "#cb181d")):
            p = priors[(priors["epoch"] == ep) & (priors["support"] == sup)].iloc[0]
            fb = isinstance(p["fallback"], str)
            ax.plot(d, mc_pred_from(p, d), "-", c=col, lw=1.6,
                    label=f"{sup}{' (fit failed -> calibrated)' if fb else ''}: sd {p['resid_sd']:.2f}")
        ax.set_xlabel("distance to 4th-nearest station d_k (km)")
        ax.set_title(ep)
        ax.set_ylim(1, 5.5)
        ax.legend(fontsize=7, loc="lower right")
    axs[0].set_ylabel("observed Mc in cell")
    fig.suptitle("Prior: Mc vs station distance. Taiwan default, Taiwan shape shifted to data (calibrated), "
                 "and fitted to Himalayan data (real data)", fontsize=10)
    fig.tight_layout()
    fig.savefig(figdir / "prior_fit.png", dpi=140)
    plt.close(fig)


def main(run_id: str, support: str | None = None) -> None:
    support = support or load_config("bmc_baseline")["prior_support"]
    rd = OUTPUTS / "runs" / run_id
    cells = pd.read_csv(rd / "cells.csv")
    priors = pd.read_csv(rd / "priors.csv")
    figdir = rd / "figures"
    figdir.mkdir(exist_ok=True)
    maps(cells, support, figdir, run_id)
    prior_fit(cells, priors, figdir)
    print("figures in", figdir)


if __name__ == "__main__":
    main(*sys.argv[1:])
