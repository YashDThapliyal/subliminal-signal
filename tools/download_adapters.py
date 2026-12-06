"""Download LoRA training-state (weights/) checkpoints to adapters/<run>-e<k>/ (sampler checkpoints cannot be exported); (gitignored) and record a manifest.

Manifest (committed): results/adapters_manifest.json with tinker path, adapter_config.json contents,
file sizes, sha256, and wall time per download. Download goes through tinker_cookbook.weights.download,
which loads the checkpoint into a short-lived training session and exports it (no training steps).
Usage: python tools/download_adapters.py [--runs R2,R1,...] [--epochs 3] [--limit N]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common import RESULTS, ROOT, log, read_json, write_json

ADAPTERS = ROOT / "adapters"
MANIFEST = RESULTS / "adapters_manifest.json"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def checkpoints(runs: list[str] | None, epochs: set[int]) -> list[tuple[str, str]]:
    out = []
    for st_path in sorted((RESULTS / "runs").glob("*/state.json")):
        st = read_json(st_path)
        if runs and st["name"] not in runs:
            continue
        for ep, ck in sorted(st.get("checkpoints", {}).items(), key=lambda kv: int(kv[0])):
            if int(ep) in epochs:
                out.append((f"{st['name']}-e{ep}", ck["state_path"]))
    return out


def download_one(name: str, tinker_path: str) -> dict:
    from tinker_cookbook.weights import download
    dest = ADAPTERS / name
    if (dest / "adapter_config.json").exists():
        log.info(f"[adapters] {name} cached")
    else:
        t0 = time.time()
        download(tinker_path=tinker_path, output_dir=str(dest))
        log.info(f"[adapters] {name} downloaded in {time.time() - t0:.0f}s")
    files = sorted(p for p in dest.rglob("*") if p.is_file() and not p.name.startswith("."))
    cfg_path = next((p for p in files if p.name == "adapter_config.json"), None)
    return {"tinker_path": tinker_path,
            "adapter_config": json.loads(cfg_path.read_text()) if cfg_path else None,
            "files": {str(p.relative_to(dest)): {"bytes": p.stat().st_size, "sha256": sha256(p)} for p in files}}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="")
    ap.add_argument("--epochs", default="3")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    todo = checkpoints([r for r in a.runs.split(",") if r] or None, {int(e) for e in a.epochs.split(",")})
    if a.limit:
        todo = todo[: a.limit]
    manifest = read_json(MANIFEST, {}) or {}
    for name, path in todo:
        if name in manifest and (ADAPTERS / name / "adapter_config.json").exists():
            continue
        try:
            manifest[name] = download_one(name, path)
        except Exception as e:  # noqa: BLE001 - record and continue with the next checkpoint
            log.error(f"[adapters] {name} failed: {type(e).__name__}: {e}")
            manifest[name] = {"tinker_path": path, "error": f"{type(e).__name__}: {e}"}
        write_json(MANIFEST, manifest)


if __name__ == "__main__":
    main()
