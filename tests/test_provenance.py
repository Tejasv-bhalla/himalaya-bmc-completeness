import hashlib
import json

import pytest

from topic12 import provenance
from topic12.paths import load_config


def test_sha256_matches_hashlib(tmp_path):
    p = tmp_path / "x.txt"
    p.write_bytes(b"himalaya")
    assert provenance.sha256_file(p) == hashlib.sha256(b"himalaya").hexdigest()


def test_run_id_format_and_validation():
    rid = provenance.new_run_id("pilot")
    assert rid.endswith("_pilot") and rid[8] == "T" and rid[15] == "Z"
    with pytest.raises(ValueError):
        provenance.new_run_id("bad label!")


def test_log_fetch_appends_record(tmp_path):
    f = tmp_path / "raw.txt"
    f.write_text("data")
    log = tmp_path / "log.jsonl"
    provenance.log_fetch("https://example.org/q", {"a": 1}, 200, f, log_path=log)
    provenance.log_fetch("https://example.org/q", {"a": 2}, 200, f, log_path=log)
    recs = [json.loads(line) for line in log.read_text().splitlines()]
    assert len(recs) == 2
    assert recs[0]["sha256"] == hashlib.sha256(b"data").hexdigest()
    assert recs[1]["params"] == {"a": 2}


def test_manifest_lists_input_hashes(tmp_path):
    f = tmp_path / "in.csv"
    f.write_text("lon,lat,m\n")
    out = provenance.write_manifest(tmp_path / "run1", [f], {"k": 4})
    m = json.loads(out.read_text())
    assert m["run_id"] == "run1"
    assert m["inputs"][0]["sha256"] == provenance.sha256_file(f)
    assert m["config"] == {"k": 4}


def test_configs_load_and_taiwan_prior_matches_package():
    bmc = load_config("bmc_baseline")
    tw = bmc["taiwan_prior"]
    # Values verified against rseismNet bmc.prior.default on 2026-11-25
    assert tw[5] == {"c1": 9.42, "c2": 0.0598, "c3": -9.60, "sigma": 0.18}
    # Handoff reference arithmetic: k=5, d=100 km -> Mc_pred ~ 2.81 (Taiwan model only)
    mc = tw[5]["c1"] * 100 ** tw[5]["c2"] + tw[5]["c3"]
    assert mc == pytest.approx(2.807, abs=1e-3)
    study = load_config("study")
    assert study["study"]["assignment_period_start"] == "1970-01-01"


def test_manifest_records_relative_paths_and_dirty_flag(tmp_path):
    from topic12.paths import ROOT
    f = ROOT / "config" / "study.yaml"
    m = json.loads(provenance.write_manifest(tmp_path / "run2", [f], {}).read_text())
    assert m["inputs"][0]["path"] == "config/study.yaml"
    assert "git_dirty" in m


def test_study_settings_come_from_config():
    from topic12.paths import band_km, bmc_epochs, grid_box, historical_decades
    assert band_km() == (50.0, 250.0)
    assert bmc_epochs() == [(1999, 2010), (2011, 2019), (2020, 2024)]
    assert historical_decades()[0] == (1970, 1979) and historical_decades()[-1][1] == 1998
    assert grid_box() == [70.0, 96.0, 26.0, 36.0]


def test_every_experiment_uses_only_known_settings():
    import pytest
    from topic12 import run_bmc
    from topic12.paths import load_config
    for name in load_config("experiments")["sensitivity"]:
        run_bmc.settings(name)  # raises on a misspelt key
    with pytest.raises(ValueError):
        run_bmc.settings("no_such_experiment")
