"""Provenance: file hashes, run IDs, fetch logs and run manifests.

Every downloaded file gets a fetch-log entry (URL, params, status, timestamp, SHA-256),
and every analysis run gets a manifest listing the hashes of its inputs.
"""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
from datetime import datetime, timezone
from pathlib import Path

from .paths import METADATA, ROOT


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_file(path: str | Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def git_dirty() -> bool | None:
    """True if tracked files differ from the commit (the run may not be reproducible from git_commit alone)."""
    try:
        out = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=ROOT,
                             capture_output=True, text=True, check=True)
        return bool(out.stdout.strip())
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None


def _rel(p: str | Path) -> str:
    p = Path(p).resolve()
    return str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else str(p)


def git_commit() -> str | None:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True
        )
        return out.stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None


def new_run_id(label: str) -> str:
    """Run IDs look like 20261125T153000Z_pilot. Label must be a short slug."""
    if not label or not all(c.isalnum() or c in "-_" for c in label):
        raise ValueError(f"run label must be a non-empty slug, got {label!r}")
    return f"{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}_{label}"


def log_fetch(
    url: str,
    params: dict,
    status: int,
    saved_to: str | Path,
    note: str = "",
    log_path: str | Path = METADATA / "fetch_log.jsonl",
) -> dict:
    """Append one fetch record to the JSONL fetch log and return it."""
    saved_to = Path(saved_to)
    rec = {
        "retrieved_utc": utc_now(),
        "url": url,
        "params": params,
        "http_status": status,
        "saved_to": str(saved_to.relative_to(ROOT) if saved_to.is_relative_to(ROOT) else saved_to),
        "bytes": saved_to.stat().st_size if saved_to.exists() else None,
        "sha256": sha256_file(saved_to) if saved_to.exists() else None,
        "note": note,
    }
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")
    return rec


def write_manifest(run_dir: str | Path, inputs: list[str | Path], config: dict) -> Path:
    """Write manifest.json for a run: inputs with hashes, config, environment, git commit."""
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "run_id": run_dir.name,
        "created_utc": utc_now(),
        "git_commit": git_commit(),
        "git_dirty": git_dirty(),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "config": config,
        "inputs": [{"path": _rel(p), "sha256": sha256_file(p)} for p in inputs],
    }
    out = run_dir / "manifest.json"
    out.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return out
