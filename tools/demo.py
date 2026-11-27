"""Live demonstration: rerun the BMC analysis, check it, and open a results page.

  make demo         reruns the baseline BMC analysis (about 2 min), then shows the results
  make demo-quick   shows the results of the presented run without rerunning

Steps printed in the terminal:
  1. inputs: events and stations per period, input fingerprints
  2. BMC run: 3 periods x 7,117 cells, 200 bootstraps, 3 priors (topic12.run_bmc, as in `make bmc`)
  3. check: the new cells.csv / priors.csv against the presented run (SHA-256)
     (the live run is then moved to outputs/demo/runs/, so outputs/runs/ keeps only the presented runs)
  4. results page: maps, tables and one worked cell, written to outputs/demo/ and opened in the browser
"""
import contextlib
import hashlib
import html
import io
import json
import shutil
import sys
import threading
import time
import webbrowser
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from topic12 import run_bmc  # noqa: E402

PRESENTED = "20261126T020335Z_bmc_baseline"
RUNS = ROOT / "outputs" / "runs"
PROC = ROOT / "data" / "processed"
OUT = ROOT / "outputs" / "demo"
SECTORS = ([0, 81, 88, 92, 200], ["NW Himalaya", "Nepal", "Sikkim–Bhutan", "Arunachal"])
CELL = (80.1, 29.9, "2020-2024")


GOOD, BAD = "\033[32m✓\033[0m", "\033[31m✗\033[0m"


def step(n: int, text: str) -> None:
    print(f"\n\033[1m[{n}/4] {text}\033[0m", flush=True)


def ok(text: str) -> None:
    print(f"   {GOOD} {text}", flush=True)


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def inputs() -> pd.DataFrame:
    cat = pd.read_csv(PROC / "analysis_catalog.csv")
    st = pd.read_csv(PROC / "stations_by_epoch.csv")
    t = pd.DataFrame({"events": cat.groupby("epoch").size(), "stations": st.groupby("epoch").size()})
    for e, r in t.iterrows():
        ok(f"{e}: {r.events:,} events, {r.stations} stations")
    man = json.loads((RUNS / PRESENTED / "manifest.json").read_text())
    want = {Path(i["path"]).name: i["sha256"] for i in man["inputs"]}
    for name in ("analysis_catalog.csv", "stations_by_epoch.csv", "region_band.geojson"):
        same = sha(PROC / name) == want.get(name)
        print(f"   {GOOD if same else BAD} {name} "
              f"{'identical to' if same else 'DIFFERS from'} the presented run's input", flush=True)
    return t


def live_run() -> tuple[str, float]:
    done = threading.Event()
    t0 = time.time()

    def ticker():
        while not done.wait(1):
            print(f"\r   running… {time.time() - t0:5.0f} s", end="", flush=True)

    th = threading.Thread(target=ticker, daemon=True)
    th.start()
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        run_id = run_bmc.run("baseline")
    done.set()
    th.join()
    secs = time.time() - t0
    print(f"\r   finished in {secs:.0f} s → outputs/runs/{run_id}/", flush=True)
    pri = pd.read_csv(RUNS / run_id / "priors.csv")
    for _, r in pri[pri["support"] == "calibrated"].iterrows():
        ok(f"{r.epoch}: calibrated prior c3 = {r.c3:.3f}, σ = {r.sigma:.3f} ({r.n_cells_obs:,} cells with data)")
    fb = pri[pri["fallback"].notna() & (pri["support"] == "data")]
    for _, r in fb.iterrows():
        print(f"   ! {r.epoch}: free 3-parameter fit rejected — {r.fallback}", flush=True)
    return run_id, secs


def check(run_id: str) -> bool:
    same = True
    for f in ("cells.csv", "priors.csv"):
        a, b = RUNS / run_id / f, RUNS / PRESENTED / f
        s = sha(a) == sha(b)
        same &= s
        n = sum(1 for _ in a.open()) - 1
        print(f"   {GOOD if s else BAD} {f}: {n:,} rows, "
              f"{'byte-identical to' if s else 'DIFFERENT from'} the presented run", flush=True)
    return same


# ---------------------------------------------------------------- figures and tables
def calibrated(run_id: str) -> pd.DataFrame:
    c = pd.read_csv(RUNS / run_id / "cells.csv")
    c = c[c["support"] == "calibrated"].copy()
    c["w"] = c["sigma_pred"] ** 2 / (c["sigma_pred"] ** 2 + c["sigma_obs"] ** 2)
    c["sector"] = pd.cut(c["lon"], SECTORS[0], labels=SECTORS[1])
    return c


def _grid(c: pd.DataFrame, col: str):
    p = c.pivot_table(index="lat", columns="lon", values=col, aggfunc="first")
    return p.columns.to_numpy(), p.index.to_numpy(), p.to_numpy()


def maps(c: pd.DataFrame) -> None:
    st = pd.read_csv(PROC / "stations_by_epoch.csv")
    epochs = sorted(c["epoch"].unique())
    fig, axs = plt.subplots(2, 2, figsize=(15, 8.6), constrained_layout=True)
    for ax, e in zip(axs.flat, epochs):
        ce = c[c["epoch"] == e]
        x, y, z = _grid(ce, "mc_post")
        _, _, po = _grid(ce, "prior_only")
        zd = np.where(po == 1, np.nan, z)
        ax.pcolormesh(x, y, z, cmap="viridis", vmin=2.3, vmax=4.3, shading="nearest", alpha=0.35)
        im = ax.pcolormesh(x, y, zd, cmap="viridis", vmin=2.3, vmax=4.3, shading="nearest")
        s = st[st["epoch"] == e]
        ax.scatter(s["lon"], s["lat"], marker="^", s=28, c="white", edgecolors="black", lw=0.6)
        ax.set_title(f"Posterior Mc, {e}  ({len(s)} stations, median {ce['mc_post'].median():.2f})", fontsize=12)
    fig.colorbar(im, ax=axs[:, 0], shrink=0.8, label="Mc (dark = complete to smaller events)")
    first, last = (c[c["epoch"] == epochs[i]].set_index(["lon", "lat"])["mc_post"] for i in (0, -1))
    d = (last - first).reset_index(name="d")
    ax = axs[1, 1]
    x, y, z = _grid(d, "d")
    im2 = ax.pcolormesh(x, y, z, cmap="RdBu_r", vmin=-1.2, vmax=1.2, shading="nearest")
    ax.set_title(f"Change {epochs[-1]} minus {epochs[0]} (blue = improved)", fontsize=12)
    fig.colorbar(im2, ax=axs[:, 1], shrink=0.8, label="ΔMc")
    for ax in axs.flat:
        ax.set_xlim(69.5, 97.5)
        ax.set_ylim(25, 37.5)
        ax.set_aspect(1 / np.cos(np.radians(31)))
        ax.grid(alpha=0.25)
    fig.savefig(OUT / "maps.png", dpi=110)
    plt.close(fig)


def arc(c: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(13, 4.2), constrained_layout=True)
    c = c.assign(lon1=np.floor(c["lon"]) + 0.5)
    for e, col in zip(sorted(c["epoch"].unique()), ["#9a9a9a", "#e08a2c", "#1f3b73"]):
        g = c[c["epoch"] == e].groupby("lon1")["mc_post"]
        q1, med, q3 = g.quantile(0.25), g.median(), g.quantile(0.75)
        ax.fill_between(med.index, q1, q3, color=col, alpha=0.15)
        ax.plot(med.index, med, "-o", color=col, ms=4, lw=2, label=e)
    for b in SECTORS[0][1:4]:
        ax.axvline(b, color="k", lw=0.8, ls=":")
    for xm, name in zip([76.5, 84.5, 90, 94.5], SECTORS[1]):
        ax.text(xm, 4.45, name, ha="center", fontsize=10)
    ax.set_ylim(2.2, 4.6)
    ax.set_xlabel("Longitude (°E), west → east")
    ax.set_ylabel("Median posterior Mc")
    ax.legend(loc="lower right")
    ax.grid(alpha=0.25)
    fig.savefig(OUT / "arc.png", dpi=110)
    plt.close(fig)


def table(df: pd.DataFrame, index: bool = True) -> str:
    if index:
        df = df.rename_axis(None).rename_axis(None, axis=1)
    return df.to_html(index=index, border=0, classes="t", na_rep="–")


def page(run_id: str, secs: float | None, identical: bool | None, inp: pd.DataFrame, c: pd.DataFrame) -> str:
    g = c.groupby("epoch")
    band = pd.DataFrame({
        "Median Mc": g["mc_post"].median().round(2),
        "Cells with data": (g["mc_obs"].apply(lambda x: x.notna().mean()) * 100).round(0).astype(int).astype(str) + "%",
        "Data-led (w ≥ 0.5)": (g["w"].apply(lambda x: (x >= 0.5).mean()) * 100).round(0).astype(int).astype(str) + "%",
    })
    sect = c.pivot_table(index="sector", columns="epoch", values="mc_post", aggfunc="median", observed=True).round(2)
    pri = pd.read_csv(RUNS / run_id / "priors.csv")
    pri = pri[pri["support"] == "calibrated"][["epoch", "c3", "sigma", "resid_mean"]]
    pri = pd.concat([pd.DataFrame([{"epoch": "Taiwan (paper)", "c3": -5.80, "sigma": 0.18, "resid_mean": None}]), pri])
    pri.columns = ["Period", "c3", "σ", "mean residual vs Taiwan"]
    pri["mean residual vs Taiwan"] = pri["c3"] + 5.80
    pri.iloc[0, 3] = None
    oos = pd.read_csv(RUNS / PRESENTED / "validation" / "prior_out_of_sample.csv")
    oos = (oos.pivot(index="held_out", columns="prior", values="cover_1sigma") * 100).round(0).astype(int)
    oos = oos[["default", "calibrated", "data"]].rename(columns={"default": "Taiwan", "data": "local fit"})
    oos.index = [i.replace("epoch=", "Period ").replace("sector=", "Sector ") + " held out" for i in oos.index]
    hist = pd.read_csv(ROOT / "outputs" / "historical" / "tables" / "regional_mc_by_period.csv")
    hist["series"] = hist["series"].replace({"NCS as published": "NCS",
                                             "NCS analysis catalogue (local ML/MD)": "NCS"})
    hist = hist[hist["series"].isin(["ISC mb (primary)", "NCS"])]
    hist = hist.pivot_table(index="period", columns="series", values="mc_mode", aggfunc="first")
    hist = hist.rename(columns={"ISC mb (primary)": "ISC Mc (mb, one scale)", "NCS": "NCS Mc (own magnitudes)"})
    lon, lat, ep = CELL
    r = c[(c["lon"].round(1) == lon) & (c["lat"].round(1) == lat) & (c["epoch"] == ep)].iloc[0]
    cell = pd.DataFrame({"Value": [
        f"{r.d_kth:.1f} km", f"{r.radius_km:.1f} km, {int(r.n_events)} events",
        f"{r.mc_obs:.2f} ± {r.sigma_obs:.2f}", f"{r.mc_pred:.2f} ± {r.sigma_pred:.3f}",
        f"w = {r.sigma_pred:.3f}² / ({r.sigma_pred:.3f}² + {r.sigma_obs:.2f}²) = {r.w:.3f}",
        f"{r.mc_post:.2f} ± {r.sigma_post:.2f}"]},
        index=["Distance to 4th station", "Radius, events inside", "Observed Mc (bootstrap MAXC)",
               "Prior Mc (calibrated)", "Data weight", "Posterior Mc"])
    run_line = (f"Rerun live just now in {secs:.0f} s: <code>outputs/demo/runs/{run_id}</code>. "
                + ("<b class=ok>Byte-identical to the presented run.</b>" if identical else
                   "<b class=bad>Differs from the presented run.</b>")) if secs else \
        f"Presented run <code>{run_id}</code> (not rerun)."
    e = html.escape
    return f"""<!doctype html><html><head><meta charset="utf-8"><title>BMC results — Himalaya</title>
<style>
body{{font:16px/1.5 -apple-system,Helvetica,Arial,sans-serif;color:#1d2433;background:#f6f7f9;margin:0}}
main{{max-width:1180px;margin:0 auto;padding:28px 20px 60px}}
h1{{font-size:28px;margin:0 0 4px}} h2{{font-size:20px;margin:34px 0 10px;border-bottom:2px solid #1f3b73;padding-bottom:4px}}
.sub{{color:#5a6478;margin:0 0 16px}} .card{{background:#fff;border:1px solid #dde1e8;border-radius:8px;padding:16px 18px;margin:12px 0}}
.answer{{background:#1f3b73;color:#fff;border:0;font-size:18px}} .answer b{{color:#ffd166}}
.grid{{display:grid;grid-template-columns:1fr 1fr;gap:16px}} @media(max-width:800px){{.grid{{grid-template-columns:1fr}}}}
table.t{{border-collapse:collapse;width:100%;font-size:15px}} .t th,.t td{{padding:6px 10px;border-bottom:1px solid #e3e6ec;text-align:right}}
.t th:first-child,.t td:first-child{{text-align:left}} .t thead th{{background:#eef1f6}}
img{{width:100%;border-radius:6px;border:1px solid #dde1e8;background:#fff}} .ok{{color:#1a7f37}} .bad{{color:#c0392b}}
code{{background:#eef1f6;padding:1px 5px;border-radius:4px;font-size:14px}} .note{{color:#5a6478;font-size:14px}}
</style></head><body><main>
<h1>Magnitude of completeness in the Himalaya</h1>
<p class=sub>Bayesian Magnitude of Completeness (Mignan et al., 2011) · NCS catalogue and stations · ESN-599 Topic 12</p>
<div class=card>{run_line}</div>
<div class="card answer">The Himalayan catalogue is complete to about <b>Mc 2.5–2.8</b> near the north-western stations and
about <b>Mc 4</b> far from them; Nepal is the weakest sector. It improved as the network grew (median
<b>{band['Median Mc'].iloc[0]:.2f} → {band['Median Mc'].iloc[-1]:.2f}</b>), and over five decades international
completeness improved from <b>mb 4.8 to 3.6</b>.</div>

<h2>Inputs</h2><div class=card>{table(inp.rename(columns={'events': 'Events in band', 'stations': 'Stations operating'}).map('{:,}'.format))}</div>

<h2>Result 1 · The Taiwan prior needs recalibration</h2>
<div class=grid><div class=card>{table(pri.round(3), index=False)}
<p class=note>Calibrated prior: Taiwan c1 = 5.96, c2 = 0.0803 kept; c3 and σ from the Himalayan observations.</p></div>
<div class=card>{table(oos)}<p class=note>Held-out cells within ±1σ of the prediction (%); 68% expected for an honest σ.</p></div></div>

<h2>Result 2 · Completeness follows the stations</h2>
<img src="maps.png" alt="Posterior Mc maps for three periods and the change map">
<p class=note>Faded cells have fewer than 4 events: their value comes from the station distance alone. Triangles: stations.</p>

<h2>Result 3 · West to east along the arc</h2>
<img src="arc.png" alt="Median Mc per degree of longitude">
<div class=grid><div class=card>{table(sect)}<p class=note>Median posterior Mc per sector (split at 81°, 88°, 92°E).</p></div>
<div class=card>{table(band)}<p class=note>Data-led: the earthquakes carry at least half the weight.</p></div></div>

<h2>Result 4 · Back to 1970</h2>
<div class=card>{table(hist)}<p class=note>ISC: body-wave magnitude mb, one scale throughout. NCS: before 1999 mb-like published values; from 1999 local ML/MD. The two series are not joined.</p></div>

<h2>One grid cell, step by step</h2>
<div class=card>{table(cell)}<p class=note>{e(f'{lon}°E {lat}°N, {ep}')}: Mc_post = w·Mc_obs + (1 − w)·Mc_pred.</p></div>
</main></body></html>"""


def main() -> None:
    quick = "--quick" in sys.argv
    OUT.mkdir(parents=True, exist_ok=True)
    print("\033[1mBMC demonstration — Himalaya, NCS catalogue and stations\033[0m")
    step(1, "Inputs (from data/processed, built by make design)")
    inp = inputs()
    if quick:
        step(2, "BMC run — skipped (--quick), using the presented run")
        run_id, secs, same = PRESENTED, None, None
        step(3, "Check — skipped")
    else:
        step(2, "BMC run: 3 periods in parallel × 7,117 cells × 200 bootstraps × 3 priors")
        run_id, secs = live_run()
        step(3, "Check against the presented run")
        same = check(run_id)
    step(4, "Results page")
    c = calibrated(run_id)
    maps(c)
    arc(c)
    (OUT / "results.html").write_text(page(run_id, secs, same, inp, c), encoding="utf-8")
    ok(f"written {OUT.relative_to(ROOT)}/results.html")
    if run_id != PRESENTED:  # keep outputs/runs/ as presented: `make report` / `make deck` use the newest baseline
        dest = OUT / "runs" / run_id
        dest.parent.mkdir(exist_ok=True)
        shutil.move(str(RUNS / run_id), dest)
        ok(f"live run kept in {dest.relative_to(ROOT)}/")
    webbrowser.open((OUT / "results.html").as_uri())


if __name__ == "__main__":
    main()
