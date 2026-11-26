"""Determinism check: compare cells.csv and priors.csv of two BMC runs (same config, same inputs).

Run: .venv/bin/python tools/compare_runs.py runs/<id_a> runs/<id_b>   (paths relative to outputs/)
"""
import hashlib
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1] / "outputs"  # args: runs/<id> determinism/<id>
a, b = ROOT / sys.argv[1], ROOT / sys.argv[2]
out = {}
for f in ("cells.csv", "priors.csv"):
    ha = hashlib.sha256((a / f).read_bytes()).hexdigest()
    hb = hashlib.sha256((b / f).read_bytes()).hexdigest()
    da, db = pd.read_csv(a / f), pd.read_csv(b / f)
    num = da.select_dtypes("number").columns
    maxdiff = float((da[num] - db[num]).abs().max().max()) if da.shape == db.shape else None
    out[f] = {"rows": len(da), "sha256_identical": ha == hb, "max_abs_diff": maxdiff}
ma, mb = (json.loads((p / "manifest.json").read_text()) for p in (a, b))
# compare input files by name and hash (older manifests stored absolute paths, newer ones relative)
ia, ib = ({Path(i["path"]).name: i["sha256"] for i in m["inputs"]} for m in (ma, mb))
out["data_inputs_identical"] = {k: ia.get(k) == ib.get(k) for k in sorted(set(ia) | set(ib)) if not k.endswith(".yaml")}
out["config_files_identical"] = {k: ia.get(k) == ib.get(k) for k in sorted(set(ia) | set(ib)) if k.endswith(".yaml")}
out["config_identical"] = ma["config"] == mb["config"]
out["git_commits"] = [ma["git_commit"][:7], mb["git_commit"][:7]]
out["git_dirty"] = [ma.get("git_dirty"), mb.get("git_dirty")]
print(json.dumps(out, indent=1))
