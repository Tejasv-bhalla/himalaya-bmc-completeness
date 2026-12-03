"""Full demonstration: rebuild every result and every figure of the paper from the raw downloads.

  make demo-full        everything, about 20 minutes on a 10-core Mac (15 of them in the analyses behind the figures)
  make demo-full-fast   everything except the four slowest analyses, about 6 minutes; their saved tables are
                        reused and the figures drawn from them are labelled on the results page

Works in a fresh copy of the project (outputs/demo/full/work/), so the presented results in data/ and
outputs/ are never touched. No network: it starts from the saved downloads in data/raw/.

Steps printed in the terminal:
  1. copy: code, settings and the raw downloads into the work folder
  2. rerun every stage in order: parse, audits, station history, study design, BMC baseline, validation,
     1970-1998 and decades, the extra analyses behind the paper's figures, and all 27 figures
  3. compare every rebuilt table, map file and figure with the presented one
     (tables and data files byte for byte, figures pixel for pixel)
  4. results page with every figure in the paper's order and its check, opened in the browser

Log of each stage: outputs/demo/full/logs/. Add --fast for the fast mode, --keep to keep the work folder, --no-open not to open the browser.
"""
import filecmp
import html
import os
import shutil
import subprocess
import sys
import threading
import time
import webbrowser
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
PRESENTED = "20261126T020335Z_bmc_baseline"
OUT = ROOT / "outputs" / "demo" / "full"
WORK = OUT / "work"
LOGS = OUT / "logs"
FIGS = OUT / "figs"
PY = sys.executable
GOOD, BAD = "\033[32m✓\033[0m", "\033[31m✗\033[0m"

# What the work folder starts from: the code and settings, plus the raw downloads (inputs, never rebuilt).
COPY = ["src", "config", "tools", "data/raw", "data/metadata", "data/synthetic"]

# The four analyses that take most of the time (thousands of bootstrap resamples): skipped by --fast.
SLOW = {"iterate": "Mc–distance iteration", "bootstrap": "synthetic test of σ0",
        "fixed": "fixed-radius bootstraps", "virtual": "virtual-station search"}
FAST_PARTS = ["fmd", "fixedplot", "highres", "six", "consistency", "time", "daynight"]
# figure -> slow analysis it is drawn from
FROM_SLOW = {"fixed": "fixed", "boxes": "iterate", "resid": "iterate", "virtual": "virtual", "a1": "bootstrap"}
FAST = "--fast" in sys.argv

# Stages in the order of the Makefile (make pipeline), then the figures. {run} = the new baseline run.
STAGES = [
    ("Parse the raw downloads", [["-m", "topic12.fetch_ncs", "--parse-only"],
                                 ["-m", "topic12.fetch_stations", "--parse-only"],
                                 ["-m", "topic12.parse_catalog"],
                                 ["-m", "topic12.fetch_isc_phases", "--parse-only"],
                                 ["-m", "topic12.fetch_isc_mags", "--parse-only"]]),
    ("Audit the catalogues (NCS against ISC)", [["-m", "topic12.audit"]]),
    ("Rebuild the station history", [["-m", "topic12.station_audit"]]),
    ("Study design: band, periods, analysis catalogue", [["-m", "topic12.phase4_options"],
                                                         ["-m", "topic12.analysis_catalog"]]),
    ("BMC baseline run (3 periods × 7,117 cells × 3 priors)", [["-m", "topic12.run_bmc"]]),
    ("Run figures and validation: out-of-sample priors, residuals, synthetic test",
     [["-m", "topic12.bmc_figures", "{run}"], ["-m", "topic12.validate", "{run}"]]),
    ("Regional Mc 1970–2024", [["-m", "topic12.historical"]]),
    ("Analyses behind the paper's figures (Mignan Figs 2–9, A1)", [["-m", "topic12.paper_figures"]])
    if not FAST else
    ("Analyses behind the paper's figures, without the four slowest", [["-m", "topic12.paper_figures", *FAST_PARTS]]),
    ("Draw all figures", [["tools/deck_figures.py", "{run}"], ["tools/paper_figs.py"]]),
]

# The paper's figures in order: (file key, title, figure of Mignan et al. 2011 it reproduces)
FIGURES = [
    ("region", "Study region, events and stations", "Fig. 1"),
    ("front", "Events against distance from the Himalayan front", ""),
    ("events", "Events per year, NCS and ISC", ""),
    ("stations", "NCS stations per year", ""),
    ("annual", "Regional Mc and reporting stations per year", ""),
    ("fmd", "Frequency–magnitude distribution, 1999–2024", "Fig. 2"),
    ("fixed", "Fixed-radius Mc maps", "Fig. 3"),
    ("workflow", "Workflow of the study", ""),
    ("highres", "High-resolution (cell-only) Mc and σ0", "Fig. 4"),
    ("boxes", "Mc against distance to the 4th station, with iteration", "Fig. 5a"),
    ("resid", "Residuals about the prior", "Fig. 5b"),
    ("prior", "Observed Mc against d4 with the three priors", ""),
    ("cell", "Worked example for one grid cell", ""),
    ("six20", "Bayesian estimation of Mc, 2020–2024", "Fig. 6"),
    ("synthetic", "Synthetic benchmark", ""),
    ("maps", "BMC maps of the three periods and the change", "Fig. 8"),
    ("arc", "Median Mc along the arc", ""),
    ("consistency", "Consistency of the Mc–distance model between periods", "Fig. 7"),
    ("virtual", "Network planning with virtual stations", ""),
    ("mctime", "Mc against time, moving windows", "Fig. 9"),
    ("sectors", "Mc against time per sector", ""),
    ("timeline", "Regional Mc per period, 1970–2024", ""),
    ("daynight", "Day and night detection", ""),
    ("six99", "Bayesian estimation of Mc, 1999–2010", "Fig. 6"),
    ("six11", "Bayesian estimation of Mc, 2011–2019", "Fig. 6"),
    ("fmdper", "Frequency–magnitude distribution of each period", ""),
    ("a1", "Synthetic test of the bootstrap uncertainty", "Fig. A1"),
]

# Rebuilt files compared with the presented ones. Manifests and logs hold times and paths, so they differ by design.
COMPARE = ["data/interim", "data/processed", "outputs/audit_catalogs", "outputs/audit_stations",
           "outputs/phase4_options", "outputs/analysis_catalog", "outputs/historical", "outputs/paper_figures"]
SKIP = {"manifest.json", "fetch_log.jsonl"}
# The run's quick-look maps carry the run id (a timestamp) in their title, so a rerun always differs there.
# Redrawn from the presented run's own cells.csv they are pixel-identical; cells.csv itself is compared.
SKIP_PREFIX = ("figures/maps_",)


def say(text: str, mark: str = GOOD) -> None:
    print(f"   {mark} {text}", flush=True)


def header(n: int, text: str) -> None:
    print(f"\n\033[1m[{n}/4] {text}\033[0m", flush=True)


def fmt(s: float) -> str:
    return f"{s:.0f} s" if s < 90 else f"{s / 60:.1f} min"


def copy_inputs() -> None:
    if WORK.exists():
        shutil.rmtree(WORK)
    for rel in COPY:
        src, dst = ROOT / rel, WORK / rel
        if not src.exists():
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        # APFS clone (-c): instant and takes no extra space; plain copy elsewhere
        r = subprocess.run(["cp", "-cR", str(src), str(dst)], capture_output=True)
        if r.returncode:
            shutil.copytree(src, dst, symlinks=True)
    for d in ("data/interim", "data/processed", "outputs", "presentation/assets/deck", "report/paper/figs"):
        (WORK / d).mkdir(parents=True, exist_ok=True)
    say(f"copied {', '.join(COPY)} → {WORK.relative_to(ROOT)}/")
    if FAST:
        shutil.copytree(ROOT / "outputs" / "paper_figures", WORK / "outputs" / "paper_figures")
        say("fast mode: saved results of the four slowest analyses copied in (" + "; ".join(SLOW.values()) + ")")


def env() -> dict:
    e = dict(os.environ, PYTHONPATH=str(WORK / "src"), MPLBACKEND="Agg", PYTHONHASHSEED="0")
    # safety: the rerun must resolve the project root to the work folder, never to the presented project
    r = subprocess.run([PY, "-c", "import topic12.paths as p; print(p.ROOT)"], cwd=WORK, env=e,
                       capture_output=True, text=True, check=True)
    if Path(r.stdout.strip()).resolve() != WORK.resolve():
        sys.exit(f"refusing to run: the code would write to {r.stdout.strip()}, not to {WORK}")
    return e


def run_stage(n: int, title: str, cmds: list, e: dict, run_id: str) -> float:
    print(f"   {n}. {title}", flush=True)
    t0, done = time.time(), threading.Event()

    def ticker():
        while not done.wait(1):
            print(f"\r      running… {fmt(time.time() - t0):>8}", end="", flush=True)

    th = threading.Thread(target=ticker, daemon=True)
    th.start()
    log = LOGS / f"{n:02d}.log"
    with log.open("w") as fh:
        for c in cmds:
            c = [a.replace("{run}", run_id) for a in c]
            fh.write(f"$ python {' '.join(c)}\n")
            fh.flush()
            r = subprocess.run([PY, *c], cwd=WORK, env=e, stdout=fh, stderr=subprocess.STDOUT)
            if r.returncode:
                done.set()
                th.join()
                print(f"\r      {BAD} failed: python {' '.join(c)}; last lines of {log.relative_to(ROOT)}:")
                print("".join(log.read_text().splitlines(True)[-15:]))
                sys.exit(1)
    done.set()
    th.join()
    secs = time.time() - t0
    print(f"\r      {GOOD} done in {fmt(secs):<10}", flush=True)
    return secs


def baseline_run() -> str:
    runs = sorted((WORK / "outputs" / "runs").glob("*_bmc_baseline"))
    return runs[-1].name if runs else ""


def same_png(a: Path, b: Path) -> bool:
    with Image.open(a) as x, Image.open(b) as y:
        return x.size == y.size and x.convert("RGBA").tobytes() == y.convert("RGBA").tobytes()


def same(a: Path, b: Path) -> bool:
    if a.suffix == ".png":
        return same_png(a, b)
    return filecmp.cmp(a, b, shallow=False)


def compare_tree(rel_new: Path, rel_old: Path, since: float) -> tuple[int, list[str], list[str], int]:
    """(files identical, files that differ, files the presented project has but the rerun did not make,
    files copied in by --fast and not rewritten since the rerun started)"""
    n_same, diff, missing, reused = 0, [], [], 0
    old_root = ROOT / rel_old
    if not old_root.exists():
        return 0, [], [], 0
    for old in sorted(p for p in old_root.rglob("*") if p.is_file()):
        rel = old.relative_to(old_root).as_posix()
        if old.name in SKIP or old.name.startswith(".") or rel.startswith(SKIP_PREFIX):
            continue
        new = WORK / rel_new / old.relative_to(old_root)
        if not new.exists():
            missing.append(str(old.relative_to(ROOT)))
        elif new.stat().st_mtime < since:
            reused += 1
        elif same(new, old):
            n_same += 1
        else:
            diff.append(str(old.relative_to(ROOT)))
    return n_same, diff, missing, reused


def compare(run_id: str, since: float) -> list[tuple[str, int, list, list]]:
    pairs = [(d, d, d) for d in COMPARE]
    pairs.append((f"outputs/runs (baseline: cells, priors, validation)", f"outputs/runs/{run_id}",
                  f"outputs/runs/{PRESENTED}"))
    rows = []
    for label, new, old in pairs:
        n, diff, miss, reused = compare_tree(Path(new), Path(old), since)
        if n + len(diff) + len(miss) + reused == 0:
            continue
        rows.append((label, n, diff, miss, reused))
        mark = GOOD if not diff and not miss else BAD
        extra = ((f", {len(diff)} differ" if diff else "") + (f", {len(miss)} not rebuilt" if miss else "")
                 + (f", {reused} reused (--fast)" if reused else ""))
        say(f"{label}: {n} files identical{extra}", mark)
        for f in (diff + miss)[:5]:
            print(f"        {f}", flush=True)
    return rows


def figures() -> list[tuple[str, str, str, str]]:
    FIGS.mkdir(parents=True, exist_ok=True)
    out = []
    for key, title, mig in FIGURES:
        new = WORK / "report" / "paper" / "figs" / f"{key}.png"
        old = ROOT / "report" / "paper" / "figs" / f"{key}.png"
        if not new.exists():
            status = "missing"
        elif not old.exists():
            status = "no reference"
        else:
            status = "identical" if same_png(new, old) else "differs"
        if new.exists():
            shutil.copyfile(new, FIGS / f"{key}.png")
        if FAST and key in FROM_SLOW:
            status += "+reused"
        out.append((key, title, mig, status))
    n = sum(s.startswith("identical") for *_, s in out)
    say(f"{n} of {len(out)} figures pixel-identical to the presented paper's figures",
        GOOD if n == len(out) else BAD)
    for key, _, _, s in out:
        if not s.startswith("identical"):
            print(f"        {key}: {s}", flush=True)
        elif s.endswith("+reused"):
            print(f"        {key}: redrawn from the saved {SLOW[FROM_SLOW[key]].split(',')[0]} (--fast)", flush=True)
    return out


def page(times: list, rows: list, figs: list, run_id: str, total: float) -> str:
    e = html.escape
    def mark(s, k):
        b = badge[s.removesuffix("+reused")]
        if s.endswith("+reused"):
            b += f" <span class=mig>drawn from the saved {e(SLOW[FROM_SLOW[k]].split(',')[0])} (fast mode)</span>"
        return b
    badge = {"identical": "<b class=ok>✓ identical to the paper</b>", "differs": "<b class=bad>✗ differs</b>",
             "missing": "<b class=bad>✗ not drawn</b>", "no reference": "<b class=bad>no presented copy</b>"}
    st = "".join(f"<tr><td>{i}</td><td>{e(t)}</td><td>{fmt(s)}</td></tr>" for i, (t, s) in enumerate(times, 1))
    cmp_ = "".join(
        f"<tr><td>{e(lab)}</td><td>{n}</td><td>{len(d)}</td><td>{len(m)}</td><td>{r or ''}</td>"
        f"<td>{'<b class=ok>✓</b>' if not d and not m else '<b class=bad>✗</b>'}</td></tr>" for lab, n, d, m, r in rows)
    gal = "".join(
        f"<figure id='{k}'><figcaption><span class=n>Figure {i}</span> {e(t)}"
        f"{f' <span class=mig>Mignan et al. {e(m)}</span>' if m else ''} {mark(s, k)}</figcaption>"
        + (f"<img src='figs/{k}.png' alt='{e(t)}' loading=lazy>" if s != "missing" else "") + "</figure>"
        for i, (k, t, m, s) in enumerate(figs, 1))
    toc = " · ".join(f"<a href='#{k}'>{i}</a>" for i, (k, *_) in enumerate(figs, 1))
    n_ok = sum(s.startswith("identical") for *_, s in figs)
    all_ok = n_ok == len(figs) and all(not d and not m for _, _, d, m, _ in rows)
    scope = ("Everything except the four slowest analyses (" + "; ".join(SLOW.values()) + ") rebuilt"
             if FAST else "Everything rebuilt")
    verdict = (f"{scope} from the raw downloads in {fmt(total)}: all {len(figs)} figures and every "
               "compared file are identical to the presented ones." if all_ok else
               f"Rebuilt in {fmt(total)}; {n_ok} of {len(figs)} figures identical. See the tables below.")
    return f"""<!doctype html><html><head><meta charset="utf-8"><title>Full rebuild — Himalaya BMC</title>
<style>
body{{font:16px/1.5 -apple-system,Helvetica,Arial,sans-serif;color:#1d2433;background:#f6f7f9;margin:0}}
main{{max-width:1180px;margin:0 auto;padding:28px 20px 60px}}
h1{{font-size:28px;margin:0 0 4px}} h2{{font-size:20px;margin:34px 0 10px;border-bottom:2px solid #1f3b73;padding-bottom:4px}}
.sub{{color:#5a6478;margin:0 0 16px}} .card{{background:#fff;border:1px solid #dde1e8;border-radius:8px;padding:16px 18px;margin:12px 0}}
.answer{{background:#1f3b73;color:#fff;border:0;font-size:18px}}
.grid{{display:grid;grid-template-columns:1fr 1fr;gap:16px}} @media(max-width:800px){{.grid{{grid-template-columns:1fr}}}}
table{{border-collapse:collapse;width:100%;font-size:15px}} th,td{{padding:6px 10px;border-bottom:1px solid #e3e6ec;text-align:left}}
thead th{{background:#eef1f6}} .ok{{color:#1a7f37}} .bad{{color:#c0392b}}
figure{{background:#fff;border:1px solid #dde1e8;border-radius:8px;padding:14px 16px;margin:16px 0}}
figcaption{{margin-bottom:10px}} .n{{font-weight:700}} .mig{{color:#5a6478;font-size:14px;margin:0 8px}}
figure img{{display:block;max-width:100%;margin:0 auto}} .toc a{{margin:0 3px}} code{{background:#eef1f6;padding:1px 5px;border-radius:4px}}
</style></head><body><main>
<h1>Full rebuild: every result and every figure</h1>
<p class=sub>Bayesian Magnitude of Completeness (Mignan et al., 2011) in the Himalaya · ESN-599 Topic 12 ·
rebuilt offline from <code>data/raw</code> in a separate copy of the project; new baseline run <code>{e(run_id)}</code></p>
<div class="card answer">{verdict}</div>
<div class=grid>
<div class=card><h3 style="margin-top:0">Stages rerun</h3><table><thead><tr><th>#</th><th>Stage</th><th>Time</th></tr></thead>
<tbody>{st}</tbody></table></div>
<div class=card><h3 style="margin-top:0">Rebuilt files against the presented ones</h3><table><thead><tr><th>Folder</th>
<th>Identical</th><th>Differ</th><th>Not rebuilt</th><th>Reused</th><th></th></tr></thead><tbody>{cmp_}</tbody></table>
<p style="color:#5a6478;font-size:14px">Tables and data files compared byte for byte, images pixel for pixel;
manifests (which record times) are not compared.</p></div></div>
<h2>The {len(figs)} figures of the paper, in order</h2>
<p class=toc>Jump to figure: {toc}</p>
{gal}
</main></body></html>"""


def main() -> None:
    keep = "--keep" in sys.argv
    t_all = time.time()
    print("\033[1mFull rebuild — every result and figure of the paper, from the raw downloads"
          + (" (fast mode)" if FAST else "") + "\033[0m")
    header(1, "Fresh copy of the project")
    for d in (LOGS, FIGS):
        if d.exists():
            shutil.rmtree(d)
    LOGS.mkdir(parents=True)
    copy_inputs()
    e = env()
    say("the rerun writes only inside the work folder")
    header(2, f"Rerun all {len(STAGES)} stages")
    times, t_run = [], time.time()
    for n, (title, cmds) in enumerate(STAGES, 1):
        times.append((title, run_stage(n, title, cmds, e, baseline_run())))
    run_id = baseline_run()
    total = time.time() - t_all
    header(3, "Compare with the presented results")
    rows = compare(run_id, t_run)
    figs = figures()
    header(4, "Results page")
    (OUT / "index.html").write_text(page(times, rows, figs, run_id, total), encoding="utf-8")
    say(f"written {(OUT / 'index.html').relative_to(ROOT)} (total {fmt(time.time() - t_all)})")
    if not keep:
        shutil.rmtree(WORK)
        say("work folder removed (rerun with --keep to inspect it)")
    if "--no-open" not in sys.argv:
        webbrowser.open((OUT / "index.html").as_uri())


if __name__ == "__main__":
    main()
