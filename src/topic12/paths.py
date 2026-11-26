"""Project paths and config loading."""

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "config"
DATA = ROOT / "data"
RAW = DATA / "raw"
INTERIM = DATA / "interim"
PROCESSED = DATA / "processed"
SYNTHETIC = DATA / "synthetic"
METADATA = DATA / "metadata"
OUTPUTS = ROOT / "outputs"


def load_config(name: str) -> dict:
    """Load config/<name>.yaml."""
    with open(CONFIG / f"{name}.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)


# Study settings shared by several stages. Read them here so that config/study.yaml is the only
# place they are defined (changing a value there changes every stage that uses it).
def band_km() -> tuple[float, float]:
    """(km south, km north) of the Himalayan front that bound the study band."""
    b = load_config("study")["region"]["band_km"]
    return float(b["south"]), float(b["north"])


def bmc_epochs() -> list[tuple[int, int]]:
    """Periods mapped with BMC, as (first year, last year)."""
    return [(int(a), int(b)) for a, b in load_config("study")["periods"]["bmc_epochs"]]


def historical_decades() -> list[tuple[int, int]]:
    """Periods before the BMC maps that get one regional Mc each."""
    return [(int(a), int(b)) for a, b in load_config("study")["periods"]["historical_decades"]]


def grid_box() -> list[float]:
    """[lon_min, lon_max, lat_min, lat_max] of the BMC grid before it is clipped to the band."""
    return [float(v) for v in load_config("study")["region"]["grid_box"]]
