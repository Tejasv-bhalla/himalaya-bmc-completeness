"""Gate A: compare the Python port with rseismNet outputs written by r/00_reproduce_reference.R.

Run:  python -m topic12.parity
Writes outputs/reference_parity/parity_report.md and parity_results.csv.
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd

from . import bmc as B
from .fmd import beta_mle, mc_val
from .paths import OUTPUTS, ROOT
from .rcompat import bw_nrd0, r_density

PAR = OUTPUTS / "reference_parity"
RDIR = PAR / "r"
BOX = [-118, -116, 33, 35]
NOTES: list[str] = []


def _rd(name):
    return pd.read_csv(RDIR / name)


def _cmp(results, check, r, py, tol, kind="abs"):
    r = np.asarray(r, float)
    py = np.asarray(py, float)
    nan_match = bool(np.array_equal(np.isnan(r), np.isnan(py)))
    both = ~np.isnan(r) & ~np.isnan(py)
    diff = float(np.max(np.abs(r[both] - py[both]))) if both.any() else 0.0
    n_bad = int(np.sum(np.abs(r[both] - py[both]) > tol)) + int(np.sum(np.isnan(r) != np.isnan(py)))
    results.append({
        "check": check, "n": int(r.size), "max_abs_diff": diff, "tolerance": tol,
        "nan_pattern_match": nan_match, "n_mismatch": n_bad, "pass": nan_match and diff <= tol,
    })


def run() -> pd.DataFrame:
    res: list[dict] = []

    # 1. mc.val on fixtures
    fx = _rd("mcval_fixtures.csv")
    for _, row in fx.iterrows():
        m = pd.read_csv(ROOT / "tests" / "fixtures" / row["fixture"])["m"].to_numpy()
        xs, ys = r_density(m, m.min() - 1, m.max() + 1)
        name = row["fixture"].removeprefix("mags_").removesuffix(".csv")
        _cmp(res, f"bw.nrd0 [{name}]", [row["bw"]], [bw_nrd0(m)], 1e-12)
        _cmp(res, f"density peak x [{name}]", [row["peak_x"]], [xs[np.argmax(ys)]], 1e-9)
        _cmp(res, f"mc.val mode [{name}]", [row["mode"]], [mc_val(m, "mode")], 1e-9)
        _cmp(res, f"mc.val mbass [{name}]", [row["mbass"]], [mc_val(m, "mbass")], 1e-9)
        _cmp(res, f"mc.val gft [{name}]", [row["gft"]], [mc_val(m, "gft")], 1e-9)
        _cmp(res, f"beta.mle [{name}]", [row["beta"]], [beta_mle(m, mc_val(m, "mode"))], 1e-9)

    m = pd.read_csv(ROOT / "tests/fixtures/mags_angular_n200.csv")["m"].to_numpy()
    rdens = _rd("density_angular_n200.csv")
    xs, ys = r_density(m, m.min() - 1, m.max() + 1)
    _cmp(res, "density curve (512 pts) x", rdens["x"], xs, 1e-12)
    _cmp(res, "density curve (512 pts) y", rdens["y"], ys, 1e-9)

    # 2-3. maps on the reference catalogue
    seism = _rd("input_seism.csv")
    st = _rd("input_stations.csv")
    maps = {
        "map_grid_mode.csv": dict(method="mode", mapping="grid", dbin=0.1),
        "map_cst_mode.csv": dict(method="mode", mapping="circle.cst", dbin=0.1, R=10),
        "map_opt_mode.csv": dict(method="mode", mapping="circle.opt", dbin=0.1, stations=st, kth=4),
        "map_grid_gft.csv": dict(method="gft", mapping="grid", dbin=0.5),
    }
    py_maps = {}
    for f, kw in maps.items():
        rm = _rd(f)
        t0 = time.time()
        pm = B.mc_geogr(seism, box=BOX, **kw)
        py_maps[f] = pm
        _cmp(res, f"{f} lon/lat", np.r_[rm["lon"], rm["lat"]], np.r_[pm["lon"], pm["lat"]], 1e-9)
        _cmp(res, f"{f} mc.obs ({time.time() - t0:.0f}s)", rm["mc.obs"], pm["mc_obs"], 1e-9)

    # 4. priors
    opt_py = py_maps["map_opt_mode.csv"]
    grid_py = py_maps["map_grid_mode.csv"]
    for k in (3, 4, 5):
        rp = _rd(f"prior_calibrated_k{k}.csv").iloc[0]
        pp, pdata = B.bmc_prior(opt_py, st, kth=k, support="calibrated")
        rdat = _rd(f"prior_calibrated_k{k}_data.csv")
        _cmp(res, f"prior calibrated k={k} d.kth", rdat["d.kth"], pdata["d_kth"], 1e-9)
        _cmp(res, f"prior calibrated k={k} c1,c2,c3,sigma",
             [rp.c1, rp.c2, rp.c3, rp.sigma], [pp["c1"], pp["c2"], pp["c3"], pp["sigma"]], 1e-9)
        rd = _rd(f"prior_data_k{k}.csv").iloc[0]
        pd_, _ = B.bmc_prior(grid_py, st, kth=k, support="data", r_compat_fallback=True)
        if bool(rd["nls_failed"]):
            # R's nls failed -> R used calibrated kth=4. Compare that fallback exactly, and
            # report separately whether scipy's optimiser converged on the same data.
            fb, _ = B.bmc_prior(grid_py, st, kth=4, support="calibrated")
            _cmp(res, f"prior data-fit k={k}: R nls FAILED -> fallback calibrated kth=4 params",
                 [rd.c1, rd.c2, rd.c3, rd.sigma], [fb["c1"], fb["c2"], fb["c3"], fb["sigma"]], 1e-9)
            NOTES.append(f"k={k}: R nls failed on the reference grid map; scipy curve_fit "
                         + ("also failed" if pd_["fallback"] else
                            f"converged (c1={pd_['c1']:.3g}, c2={pd_['c2']:.3g}, c3={pd_['c3']:.3g}, sigma={pd_['sigma']:.3g})")
                         + ". Optimiser behaviour differs; not a port error.")
        else:
            _cmp(res, f"prior data-fit k={k} c1,c2,c3,sigma (R nls vs scipy curve_fit)",
                 [rd.c1, rd.c2, rd.c3, rd.sigma], [pd_["c1"], pd_["c2"], pd_["c3"], pd_["sigma"]], 1e-3)

    # 5. bayes
    bi = _rd("bayes_input.csv").rename(columns={"mc.obs": "mc_obs", "sigma.obs": "sigma_obs"})
    bo = _rd("bayes_output.csv")
    pb = B.bmc_bayes(bi, bo["mc.pred"], bo["sigma.pred"])
    _cmp(res, "bmc.bayes mc.post", bo["mc.post"], pb["mc_post"], 1e-12)
    _cmp(res, "bmc.bayes sigma.post", bo["sigma.post"], pb["sigma_post"], 1e-12)

    # 6. wrapper with bootstrap: R and numpy RNGs differ, so compare statistically
    rw = _rd("bmc_wrapper.csv")
    t0 = time.time()
    pw, _ = B.bmc(seism, st, box=BOX, dbin=0.1, rng=np.random.default_rng(59912))
    secs = time.time() - t0
    obs_r, obs_p = rw["mc.obs"].to_numpy(), pw["mc_obs"].to_numpy()
    both = ~np.isnan(obs_r) & ~np.isnan(obs_p)
    frac_01 = float(np.mean(np.abs(obs_r[both] - obs_p[both]) <= 0.1 + 1e-9))
    res.append({"check": f"bmc() wrapper: cells with observed Mc identical in R and Python ({secs:.0f}s)",
                "n": int(obs_r.size), "max_abs_diff": float(np.sum(np.isnan(obs_r) != np.isnan(obs_p))),
                "tolerance": 0, "nan_pattern_match": bool(np.array_equal(np.isnan(obs_r), np.isnan(obs_p))),
                "n_mismatch": int(np.sum(np.isnan(obs_r) != np.isnan(obs_p))),
                "pass": bool(np.array_equal(np.isnan(obs_r), np.isnan(obs_p)))})
    res.append({"check": "bmc() wrapper: share of cells with |mc.obs diff| <= 0.1 (bootstrap noise)",
                "n": int(both.sum()), "max_abs_diff": float(np.max(np.abs(obs_r[both] - obs_p[both]))),
                "tolerance": 0.95, "nan_pattern_match": True, "n_mismatch": int(np.sum(~(np.abs(obs_r[both] - obs_p[both]) <= 0.1 + 1e-9))),
                "pass": frac_01 >= 0.95, "value": frac_01})
    sr, sp = rw["sigma.obs"].to_numpy(), pw["sigma_obs"].to_numpy()
    ok = ~np.isnan(sr) & ~np.isnan(sp)
    med_r, med_p = float(np.median(sr[ok])), float(np.median(sp[ok]))
    res.append({"check": f"bmc() wrapper: median sigma.obs R={med_r:.4f} vs Python={med_p:.4f}",
                "n": int(ok.sum()), "max_abs_diff": abs(med_r - med_p), "tolerance": 0.2 * med_r,
                "nan_pattern_match": True, "n_mismatch": 0, "pass": abs(med_r - med_p) <= 0.2 * med_r})
    post_d = np.abs(rw["mc.post"].to_numpy() - pw["mc_post"].to_numpy())
    res.append({"check": "bmc() wrapper: 95th percentile |mc.post diff|",
                "n": int(post_d.size), "max_abs_diff": float(np.quantile(post_d, 0.95)), "tolerance": 0.1,
                "nan_pattern_match": True, "n_mismatch": int(np.sum(post_d > 0.1)),
                "pass": float(np.quantile(post_d, 0.95)) <= 0.1})

    df = pd.DataFrame(res)
    df.to_csv(PAR / "parity_results.csv", index=False)
    _report(df, len(seism), len(st))
    return df


def _report(df: pd.DataFrame, n_ev: int, n_st: int) -> None:
    lines = [
        "# Gate A — Python port vs rseismNet (R)", "",
        f"Reference data: rseismNet example catalogue (Hauksson et al. 2012, Southern California), "
        f"2008 onward, box {BOX}: {n_ev} events, {n_st} CI stations. Inputs exported by R and read by both.",
        "Magnitude fixtures in tests/fixtures are SYNTHETIC test vectors.", "",
        f"**Result: {int(df['pass'].sum())}/{len(df)} checks pass.**", "",
        "| Check | n | max abs diff | tolerance | mismatches | pass |", "|---|---:|---:|---:|---:|:---:|",
    ]
    for _, r in df.iterrows():
        lines.append(f"| {r['check']} | {r['n']} | {r['max_abs_diff']:.3g} | {r['tolerance']:.3g} | "
                     f"{r['n_mismatch']} | {'PASS' if r['pass'] else 'FAIL'} |")
    if NOTES:
        lines += ["", "## Notes", *[f"- {n}" for n in NOTES]]
    session = (RDIR / "session_info.txt")
    if session.exists():
        lines += ["", "## R session", "```", session.read_text()[:1500], "```"]
    (PAR / "parity_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    out = run()
    print(out[["check", "max_abs_diff", "n_mismatch", "pass"]].to_string())
    print(f"\n{int(out['pass'].sum())}/{len(out)} pass")
