"""Builds results/phase1/confirmation_plan.json from development results only (docs/PHASE1_PREREGISTRATION.md).

Run in the repo venv after stage 2 (dev-B), 1C (dev-A) and 1D (dev-A). The plan is committed before any held-out run.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from p1_analysis import GROUPS, OUT, load, score, summarize_split  # noqa: E402

COARSE = GROUPS + ["attn", "mlp", "head"]
VALIDATION = ["OWL-s2", "OWL-fresh", "EAGLE", "TREE"]
# pre-registered 1D sites and the exploratory earliest-0.5 sites (results/deviations.jsonl)
ABLATION_SITES = {"preregistered": [("OWL", 32, "F"), ("OWL", 34, "A"), ("WOLF", 32, "F"), ("WOLF", 35, "A")],
                  "exploratory": [("OWL", 21, "A"), ("OWL", 24, "A"), ("WOLF", 17, "A"), ("WOLF", 25, "A")]}

GOALS = {  # goal: (pair, code, target, off-target, target test, off-target test)
    "S1": ("OWL", "N<-P", "period", "phoenix", lambda t: t >= 0.5, lambda o: o <= 0.2),
    "S2": ("OWL", "N<-P", "phoenix", "period", lambda t: t >= 0.5, lambda o: o <= 0.2),
    "S3": ("WOLF", "N<-P", "wolf", "period", lambda t: t >= 0.5, lambda o: o <= 0.2),
    "S4": ("WOLF", "P<-N", "period", "wolf", lambda t: 1 - t >= 0.5, lambda o: o >= 0.8),
}


def selectivity(s: dict) -> dict:
    out = {}
    for g, (pair, code, tgt, off, ok_t, ok_o) in GOALS.items():
        best = None
        for c, v in s.items():
            p, cd, _ = c.split("|")
            if p != pair or cd != code or v["disruption"]["disruptive"]:
                continue
            t, o = v[tgt]["phi"], v[off]["phi"]
            if not (ok_t(t) and ok_o(o)):
                continue
            margin = (t - o) if code == "N<-P" else (1 - t) - (1 - o)
            if best is None or margin > best["margin"]:
                best = {"cond": c, "target_phi": t, "offtarget_phi": o, "margin": margin}
        out[g] = best or "not found on development data"
    return out


def noise_floor(split: str = "devB") -> dict:
    """|m(R1) - m(R1_s2)| per behavior vs each pair's gap; below floor if gap < 2x."""
    r1, r1s = load(split, "OWL|N|all"), load(split, "OWL-s2|N|all")
    ix = np.arange(len(r1["pw"]))
    out = {}
    for pair, behs in (("OWL", ["period", "phoenix", "owl"]), ("WOLF", ["wolf", "period", "phoenix"])):
        dp, dn = load(split, f"{pair}|P|all"), load(split, f"{pair}|N|all")
        for b in behs:
            floor = abs(score(r1, b, ix) - score(r1s, b, ix))
            gap = abs(score(dp, b, ix) - score(dn, b, ix))
            out[f"{pair}|{b}"] = {"gap": gap, "floor": floor, "below_floor": bool(gap < 2 * floor)}
    return out


def localize_conds(best: dict, sel: dict) -> list[str]:
    conds = []
    for pair in ("OWL", "WOLF"):
        conds += [f"{pair}|P|all", f"{pair}|N|all", f"{pair}|B0|none"]
        conds += [f"{pair}|{code}|{u}" for u in COARSE for code in ("P<-N", "N<-P")]
        for k, v in best.items():
            if not k.startswith(f"{pair}|"):
                continue
            u = v["unit"]
            conds += [f"{pair}|{code}|{u}" for code in ("P<-N", "N<-P")]
            conds += [f"{pair}|{code}|rand{sd}:{u}" for sd in range(3) for code in ("N<-P", "P<-N")]
            if pair == "OWL":
                conds += [f"OWL|P<-same|{u}", f"OWL|N<-same|{u}"]
    conds += [v["cond"] for v in sel.values() if isinstance(v, dict)]
    units = sorted({v["unit"] for v in best.values()})
    for pair in VALIDATION:
        conds += [f"{pair}|P|all", f"{pair}|N|all"]
        conds += [f"{pair}|{code}|{u}" for u in units for code in ("P<-N", "N<-P")]
    return list(dict.fromkeys(conds))


def patch_sites() -> dict:
    from p1_patch_analysis import PAIR_BEH, top_sites
    out = {}
    for pair in ("OWL", "WOLF"):
        s = json.loads((OUT / f"patch_devA_{pair}.json").read_text())
        for beh in PAIR_BEH[pair]:
            if beh == "period2":
                continue
            for d in ("denoise", "noise"):
                out[f"{pair}|{beh}|{d}"] = top_sites(s, beh, d)
    return out


def build() -> dict:
    sB = summarize_split("devB")
    best = json.loads((OUT / "stage2b_plan.json").read_text())["best"]
    sel = selectivity(sB)
    samples = [f"{p}|{c}|all" for p in ("OWL", "WOLF") for c in ("P", "N")]
    samples += [v["cond"] for v in sel.values() if isinstance(v, dict)]
    plan = {
        "note": "Fixed from development data only; committed before any held-out evaluation.",
        "noise_floor_devB": noise_floor(),
        "stage2_best_units": best,
        "selectivity_dev": sel,
        "localize": localize_conds(best, sel),
        "patching": {"full_sweep_pairs": ["OWL", "WOLF"], "selected_sites_devA": patch_sites(),
                     "validation_pairs_denoise_resid_only": VALIDATION},
        "ablation": {"sites": ABLATION_SITES, "n_rand": 20},
        "samples": {"conds": list(dict.fromkeys(samples)), "n": 20, "prompts": "H_anim", "seed": 0, "temperature": 1.0},
    }
    (OUT / "confirmation_plan.json").write_text(json.dumps(plan, indent=1))
    return plan


if __name__ == "__main__":
    p = build()
    print(json.dumps({k: p[k] for k in ("noise_floor_devB", "selectivity_dev")}, indent=1))
    print(len(p["localize"]), "localize conditions;", p["samples"]["conds"])
