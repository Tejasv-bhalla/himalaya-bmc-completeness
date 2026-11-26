"""Guard: synthetic material must never sit among empirical data or be referenced by configs."""

from topic12.paths import CONFIG, PROCESSED, RAW


def test_no_synthetic_files_in_empirical_dirs():
    for d in (RAW, PROCESSED):
        bad = [p.name for p in d.rglob("*") if "synthetic" in p.name.lower()]
        assert not bad, f"synthetic-named files in {d}: {bad}"


def test_configs_do_not_point_at_synthetic_data():
    for cfg in CONFIG.glob("*.yaml"):
        assert "data/synthetic" not in cfg.read_text().lower(), cfg.name
