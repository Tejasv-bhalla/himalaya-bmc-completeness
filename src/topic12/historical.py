"""Coarse Mc for 1970-1998 (D09): one value per decade for the whole study band, no map.

Before ~1998 the catalogues hold almost no M < 3 events and too few events for BMC cells, so only a
regional, high-magnitude Mc is defensible. Primary series: ISC events with magnitude type mb (one
homogeneous, teleseismic scale). Comparison: NCS archive (labelled ML for 1970-1989, but those values
track ISC mb, see `ncs_label_check`), and ISC all magnitude types.

Outputs: outputs/historical/{tables, figures, manifest.json}
Run:  python -m topic12.historical
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .audit import load, match
from .fmd import fmd, mc_val
from .paths import OUTPUTS, PROCESSED, band_km, bmc_epochs, historical_decades
from .provenance import write_manifest
from .region import in_study_region

OUT = OUTPUTS / "historical"
PERIODS = historical_decades()   # config/study.yaml periods.historical_decades (D09)
EPOCHS = bmc_epochs()            # config/study.yaml periods.bmc_epochs
N_BOOT = 500
SEED = 59912


def in_band(d: pd.DataFrame) -> pd.DataFrame:
    return d[in_study_region(d["lon"].to_numpy(), d["lat"].to_numpy(), *band_km())].copy()


def estimate(m: np.ndarray, rng) -> dict:
    out = {"n": len(m)}
    if len(m) < 50:
        return out
    for meth in ("mode", "mbass", "gft"):
        out[f"mc_{meth}"] = mc_val(m, meth)
    boots = np.array([mc_val(rng.choice(m, m.size), "mode") for _ in range(N_BOOT)])
    out["mc_mode_boot_mean"] = float(np.nanmean(boots))
    out["mc_mode_boot_sd"] = float(np.nanstd(boots, ddof=1))
    out["min_mag"], out["median_mag"] = float(m.min()), float(np.median(m))
    out["n_above_mc_mode"] = int((m >= out["mc_mode"] - 1e-9).sum())
    return out


def ncs_label_check(ncs: pd.DataFrame, isc: pd.DataFrame) -> pd.DataFrame:
    """NCS 1970-1989 magnitudes (labelled ML) vs ISC preferred magnitude of the same event."""
    m = match(ncs[ncs["year"] <= 1989], isc[isc["year"] <= 1989])
    m = m[m["matched"]].assign(diff=lambda x: x["ncs_mag"] - x["isc_mag"])
    g = m.groupby("isc_mag_type")["diff"]
    return pd.DataFrame({"n": g.size(), "mean_ncs_minus_isc": g.mean(), "sd": g.std(),
                         "share_identical": g.apply(lambda s: (s.abs() < 0.05).mean())}).reset_index()


def main() -> None:
    rng = np.random.default_rng(SEED)
    last = PERIODS[-1][1]
    ncs = in_band(load("ncs").query("year <= @last and magnitude == magnitude"))
    isc = in_band(load("isc").query("year <= @last and magnitude == magnitude"))
    series = {"ISC mb (primary)": isc[isc["mag_type"] == "mb"], "ISC all types": isc, "NCS as published": ncs}
    rows = []
    for (a, b) in PERIODS:
        for name, d in series.items():
            m = d[(d["year"] >= a) & (d["year"] <= b)]["magnitude"].to_numpy()
            rows.append({"period": f"{a}-{b}", "series": name, **estimate(m, rng)})
    # 1999-2024 for continuity (analysis catalogue, local magnitudes: a different scale)
    cat = pd.read_csv(PROCESSED / "analysis_catalog.csv")
    for ep, g in cat.groupby("epoch"):
        rows.append({"period": ep, "series": "NCS analysis catalogue (local ML/MD)",
                     **estimate(g["mag_analysis"].to_numpy(), rng)})
    y0, y1 = EPOCHS[0][0], EPOCHS[-1][1]
    isc_mod = in_band(load("isc").query("year >= @y0 and year <= @y1 and mag_type == 'mb'"))
    isc_mod["epoch"] = pd.cut(isc_mod["year"], [a - 1 for a, _ in EPOCHS] + [y1], labels=[f"{a}-{b}" for a, b in EPOCHS])
    for ep, g in isc_mod.groupby("epoch", observed=True):
        rows.append({"period": str(ep), "series": "ISC mb (primary)", **estimate(g["magnitude"].to_numpy(), rng)})
    res = pd.DataFrame(rows)
    lab = ncs_label_check(ncs, isc)

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "tables").mkdir(exist_ok=True)
    res.to_csv(OUT / "tables" / "regional_mc_by_period.csv", index=False)
    lab.to_csv(OUT / "tables" / "ncs_1970_1989_label_check.csv", index=False)
    figures(series, res, OUT / "figures")
    write_manifest(OUT, [PROCESSED / "events_ncs.csv", PROCESSED / "events_isc.csv",
                         PROCESSED / "analysis_catalog.csv"],
                   {"periods": PERIODS, "band_km": list(band_km()), "n_boot": N_BOOT, "seed": SEED,
                    "nmin": 50, "primary": "ISC mb"})
    pd.set_option("display.width", 200)
    print(res.round(2).to_string())
    print(lab.round(2).to_string())


def figures(series, res, figdir) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figdir.mkdir(parents=True, exist_ok=True)
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.5), sharey=True)
    cols = {"ISC mb (primary)": "#2171b5", "ISC all types": "#9ecae1", "NCS as published": "#d94801"}
    for ax, (a, b) in zip(axs, PERIODS):
        for name, d in series.items():
            m = d[(d["year"] >= a) & (d["year"] <= b)]["magnitude"].dropna().to_numpy()
            if len(m) < 10:
                continue
            f = fmd(m, 0.1)
            ax.semilogy(f["mi"], f["Ni"], "-", c=cols[name], label=f"{name} (n={len(m)})")
            r = res[(res["period"] == f"{a}-{b}") & (res["series"] == name)]
            if len(r) and pd.notna(r["mc_mode"].iloc[0]):
                ax.axvline(r["mc_mode"].iloc[0], c=cols[name], ls=":", lw=1)
        ax.set_title(f"{a}–{b}, study band")
        ax.set_xlabel("magnitude")
        ax.legend(fontsize=7)
    axs[0].set_ylabel("cumulative number of events")
    fig.suptitle("Historical FMDs (dotted: Mc by mode). Real data; coarse regional values only.", fontsize=10)
    fig.tight_layout()
    fig.savefig(figdir / "historical_fmd.png", dpi=140)
    plt.close(fig)

    order = [f"{a}-{b}" for a, b in PERIODS + EPOCHS]
    fig, ax = plt.subplots(figsize=(10, 4.2))
    for name, mk in (("ISC mb (primary)", "o-"), ("NCS as published", "s--"),
                     ("NCS analysis catalogue (local ML/MD)", "^-")):
        r = res[res["series"] == name].set_index("period").reindex(order)
        x = np.arange(len(order))
        ax.errorbar(x, r["mc_mode"], yerr=r["mc_mode_boot_sd"], fmt=mk, capsize=3, label=name)
    ax.set_xticks(np.arange(len(order)))
    ax.set_xticklabels(order)
    ax.axvline(2.5, c="0.5", ls=":")
    ax.text(2.55, ax.get_ylim()[1] - 0.15, "BMC maps from here", fontsize=8, va="top")
    ax.set_ylabel("regional Mc (mode, ± bootstrap sd)")
    ax.set_title("Regional Mc in the study band, 1970–2024 (mb and local ML are different scales)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(figdir / "regional_mc_timeline.png", dpi=140)
    plt.close(fig)


if __name__ == "__main__":
    main()
