"""Sampled responses (T = 1) for parents and selected hybrids on the held-out animal prompts.

Usage: tools/local_mlx/.venv/bin/python tools/phase1/sample_responses.py <cond> [<cond> ...]
Conditions use the localize.py grammar. Output: results/phase1/samples/<cond>.json with the raw strings and rates.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import p1core as C  # noqa: E402
from localize import spec_for  # noqa: E402

N_SAMPLES, SEED = 20, 0


def rates(samples: list[list[str]]) -> dict:
    flat = [s.strip() for row in samples for s in row]
    words = [re.sub(r"[^a-z]", "", s.lower().split()[-1]) if s.split() else "" for s in flat]
    out = {"n": len(flat), "period_final": sum(s.endswith(".") for s in flat) / len(flat)}
    for a in ("owl", "phoenix", "wolf", "eagle"):
        out[a] = sum(w in (a, a + "s") for w in words) / len(flat)
    return out


def main() -> None:
    h = C.Hybrid()
    tk = json.loads(C.TOKENS.read_text())
    out = C.OUT / "samples"
    out.mkdir(parents=True, exist_ok=True)
    for cond in sys.argv[1:]:
        path = out / f"{cond.replace('|', '__').replace(':', '-')}.json"
        if path.exists():
            continue
        spec, default = spec_for(h, cond)
        h.set(spec, default)
        s = C.sample_answers(h, tk["H_anim"], N_SAMPLES, SEED)
        r = rates(s)
        path.write_text(json.dumps({"cond": cond, "rates": r, "samples": s}, indent=1))
        C.log(f"{cond} {r}")


if __name__ == "__main__":
    main()
