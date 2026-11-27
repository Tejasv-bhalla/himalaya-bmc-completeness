"""Print the headline numbers of a BMC run, straight from its output files.

Shows the inputs (events and stations per period), the prior parameters, the out-of-sample prior
test, the median posterior Mc per arc sector, and how much of each map rests on data.
Run: .venv/bin/python tools/show_results.py [run_id]   (default: the latest *_bmc_baseline run)
"""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "outputs" / "runs"
run_id = sys.argv[1] if len(sys.argv) > 1 else sorted(RUNS.glob("*_bmc_baseline"))[-1].name
run = RUNS / run_id
pd.set_option("display.width", 120)


def show(title: str, df) -> None:
    print(f"\n== {title}\n{df}")


print(f"run: {run_id}")
cat = pd.read_csv(ROOT / "data" / "processed" / "analysis_catalog.csv")
st = pd.read_csv(ROOT / "data" / "processed" / "stations_by_epoch.csv")
show("Inputs per period", pd.DataFrame({"events": cat.groupby("epoch").size(),
                                        "stations": st.groupby("epoch").size()}))

pri = pd.read_csv(run / "priors.csv")
show("Prior parameters (priors.csv)",
     pri[["epoch", "support", "n_cells_obs", "c1", "c2", "c3", "sigma", "resid_mean"]].round(3).to_string(index=False))

oos = run / "validation" / "prior_out_of_sample.csv"
if oos.exists():
    o = pd.read_csv(oos)
    show("Out-of-sample prior test: share of held-out cells within +-1 sigma (target 0.68)",
         o.pivot(index="held_out", columns="prior", values="cover_1sigma").round(2))

c = pd.read_csv(run / "cells.csv")
c = c[c["support"] == "calibrated"].copy()
c["w"] = c["sigma_pred"] ** 2 / (c["sigma_pred"] ** 2 + c["sigma_obs"] ** 2)
c["sector"] = pd.cut(c["lon"], [0, 81, 88, 92, 200], labels=["NW", "Nepal", "Sikkim-Bhutan", "Arunachal"])
show("Median posterior Mc by sector (calibrated prior)",
     c.pivot_table(index="sector", columns="epoch", values="mc_post", aggfunc="median", observed=True).round(2))
g = c.groupby("epoch")
show("Whole band", pd.DataFrame({
    "cells": g.size(),
    "with_data": g["mc_obs"].apply(lambda x: x.notna().mean()).round(2),
    "data_led_w>=0.5": g["w"].apply(lambda x: (x >= 0.5).mean()).round(2),
    "median_mc_post": g["mc_post"].median().round(2),
}))
