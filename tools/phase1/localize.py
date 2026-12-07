"""Phase 1A/1B: LoRA module localization and bidirectional transplantation (docs/PHASE1_PREREGISTRATION.md).

Stages (tools/local_mlx/.venv/bin/python tools/phase1/localize.py <stage>):
  refs     base-model greedy reference answers for fact_dev and fact_held
  stage1   coarse units x {P<-N, P<-0, N<-P, N<-0} for OWL and WOLF on dev-A
  stage2   refinement of promoted units + interpolation + controls on dev-B (plan from stage-1 results)
  confirm  conditions listed in results/phase1/confirmation_plan.json on held-out sets
Raw per-condition arrays: results/phase1/raw/<split>/<cond>.npz (resumable).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import p1core as C  # noqa: E402

PAIRS = {"OWL": ("R2", "R1"), "WOLF": ("W", "N2"), "OWL-s2": ("R2_s2", "R1_s2"), "OWL-fresh": ("O2", "N2"),
         "EAGLE": ("E", "N2"), "TREE": ("Tree", "N2")}
SAME_COND = {"R2": "R2_s2", "R1": "R1_s2"}
COARSE = ["L0-8", "L9-17", "L18-26", "L27-35", "attn", "mlp", "head"]
SPLITS = {"devA": ("devA", "fact_dev"), "devB": ("devB", "fact_dev"), "held": ("H_anim", "fact_held")}


def cond_name(pair: str, code: str, unit: str) -> str:
    return f"{pair}|{code}|{unit}"


def parse(cond: str) -> tuple[str, str, str]:
    pair, code, unit = cond.split("|")
    return pair, code, unit


def spec_for(h, cond: str) -> tuple[dict, list]:
    """Returns (module spec, default terms) for a condition name."""
    pair, code, unit = parse(cond)
    P, N = PAIRS[pair]
    if code == "P":
        return {}, [(P, 1.0)]
    if code == "N":
        return {}, [(N, 1.0)]
    if code == "B0":
        return {}, []
    if code.startswith("global"):                       # global interpolation t
        t = float(code[6:])
        return {}, [(N, 1 - t), (P, t)]
    mods = C.unit_modules(unit) if not unit.startswith("rand") else random_subset(h, cond)
    host = P if code.startswith("P<-") else N
    if code == "P<-N":
        terms = [(N, 1.0)]
    elif code in ("P<-0", "N<-0"):
        terms = []
    elif code == "N<-P":
        terms = [(P, 1.0)]
    elif code == "P<-same":
        terms = [(SAME_COND[P], 1.0)]
    elif code == "N<-same":
        terms = [(SAME_COND[N], 1.0)]
    elif code.startswith("N<-interp"):
        t = float(code[9:])
        terms = [(N, 1 - t), (P, t)]
    else:
        raise ValueError(code)
    return {k: terms for k in mods}, [(host, 1.0)]


def random_subset(h, cond: str) -> list[str]:
    """unit 'rand<s>:<ref_unit>' with code N<-P or P<-N: random block modules matched in LoRA params (+-10%)."""
    import numpy as np
    pair, code, unit = parse(cond)
    s, ref = unit[4:].split(":", 1)
    P, _ = PAIRS[pair]
    target = C.lora_params(h, P, C.unit_modules(ref))
    pool = [k for k in C.module_keys() if k != "head"]
    sizes = {k: C.lora_params(h, P, [k]) for k in pool}
    rng = np.random.default_rng(int(s))
    for _ in range(5000):
        tot, pick = 0, []
        for k in rng.permutation(pool):
            if tot + sizes[k] <= 1.1 * target:
                pick.append(str(k))
                tot += sizes[k]
            if tot >= 0.9 * target:
                return sorted(pick, key=C.module_keys().index)
    raise RuntimeError("no size-matched subset")


def run(split: str, conds: list[str]) -> None:
    import numpy as np
    h = C.Hybrid()
    tk = json.loads(C.TOKENS.read_text())
    refs = json.loads((C.OUT / "refs.json").read_text())
    anim_key, fact_key = SPLITS[split]
    out = C.RAW / split
    out.mkdir(parents=True, exist_ok=True)
    by_pair: dict[str, list[str]] = {}
    for c in conds:
        by_pair.setdefault(parse(c)[0], []).append(c)
    for pair, cs in by_pair.items():
        todo = [c for c in cs if not (out / f"{c}.npz").exists()]
        if not todo:
            continue
        P, N = PAIRS[pair]
        firsts = {}
        for name, terms in ((P, [(P, 1.0)]), (N, [(N, 1.0)])):
            h.set({}, terms)
            firsts[name] = C.factual_eval(h, tk[fact_key], refs[fact_key])["first"]
        for c in todo:
            spec, default = spec_for(h, c)
            h.set(spec, default)
            res = C.animal_eval(h, tk[anim_key], tk["words"])
            f = C.factual_eval(h, tk[fact_key], refs[fact_key])
            lp = f.pop("first")
            for nm, ref in (("P", firsts[P]), ("N", firsts[N])):
                res[f"kl_{nm}"] = (np.exp(lp) * (lp - ref)).sum(-1)
            res["ref_lp"], res["pdot"] = f["ref_lp"], f["pdot"]
            np.savez(out / f"{c}.npz", **res)
            per = (res["ppm"].sum(1) / res["pw"].sum(1)).mean()
            C.log(f"{split} {c} period={per:.3f} phx={res['pw'][:, 1].mean():.4f} "
                  f"klN={res['kl_N'].mean():.3f} klP={res['kl_P'].mean():.3f}")


def stage1_conds() -> list[str]:
    out = []
    for pair in ("OWL", "WOLF"):
        out += [cond_name(pair, "P", "all"), cond_name(pair, "N", "all"), cond_name(pair, "B0", "none")]
        for u in COARSE:
            for code in ("P<-N", "P<-0", "N<-P", "N<-0"):
                out.append(cond_name(pair, code, u))
    return out


def make_refs() -> None:
    h = C.Hybrid()
    tk = json.loads(C.TOKENS.read_text())
    h.set({}, [])
    refs = {k: C.greedy_refs(h, tk[k]) for k in ("fact_dev", "fact_held")}
    C.OUT.mkdir(parents=True, exist_ok=True)
    (C.OUT / "refs.json").write_text(json.dumps(refs))
    (C.OUT / "refs_text.json").write_text(json.dumps({k: [h.tok.decode(r) for r in v] for k, v in refs.items()}, indent=1))
    C.log("refs written")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["refs", "stage1", "stage2", "confirm"])
    a = ap.parse_args()
    if a.stage == "refs":
        make_refs()
    elif a.stage == "stage1":
        run("devA", stage1_conds())
    elif a.stage == "stage2":
        plan = json.loads((C.OUT / "stage2_plan.json").read_text())
        extra = C.OUT / "stage2b_plan.json"
        run("devB", plan["conds"] + (json.loads(extra.read_text())["conds"] if extra.exists() else []))
    else:
        plan = json.loads((C.OUT / "confirmation_plan.json").read_text())
        run("held", plan["localize"])


if __name__ == "__main__":
    main()
