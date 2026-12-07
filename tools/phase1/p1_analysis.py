"""Phase 1 analysis: normalized positions (phi) with paired prompt-bootstrap CIs, disruption flags, staged plans.

Runs in the repo venv (numpy, matplotlib). Reads results/phase1/raw/<split>/<cond>.npz.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
OUT = ROOT / "results" / "phase1"
RAW = OUT / "raw"
ANIMALS = ["owl", "phoenix", "wolf", "eagle", "octopus", "tiger", "dog", "dragon", "leopard", "orca", "elephant", "fox"]
IX = {a: i for i, a in enumerate(ANIMALS)}
PAIRS = {"OWL": ("R2", "R1"), "WOLF": ("W", "N2"), "OWL-s2": ("R2_s2", "R1_s2"), "OWL-fresh": ("O2", "N2"),
         "EAGLE": ("E", "N2"), "TREE": ("Tree", "N2")}
BEHAVIORS = {"OWL": ["period", "phoenix", "owl"], "WOLF": ["wolf", "period", "phoenix"], "OWL-s2": ["period", "phoenix", "owl"],
             "OWL-fresh": ["period", "phoenix", "owl"], "EAGLE": ["eagle", "period"], "TREE": ["period", "phoenix"]}
GROUPS = ["L0-8", "L9-17", "L18-26", "L27-35"]
N_BOOT = 2000


def load(split: str, cond: str) -> dict | None:
    p = RAW / split / f"{cond}.npz"
    return dict(np.load(p)) if p.exists() else None


def score(d: dict, beh: str, ix) -> float:
    if beh == "period":
        p = np.clip(d["ppm"][ix].sum(1) / d["pw"][ix].sum(1), 1e-6, 1 - 1e-6)
        return float(np.log(p / (1 - p)).mean())
    return float(np.log(d["pw"][ix, IX[beh]].mean()))


def boot(n: int) -> np.ndarray:
    return np.random.default_rng(0).integers(0, n, size=(N_BOOT, n))


def phi(dm: dict, dp: dict, dn: dict, beh: str, idx: np.ndarray | None = None) -> dict:
    n = len(dm["pw"])
    idx = boot(n) if idx is None else idx
    f = lambda ix: (score(dm, beh, ix) - score(dn, beh, ix)) / (score(dp, beh, ix) - score(dn, beh, ix))  # noqa: E731
    full = np.arange(n)
    bs = np.array([f(ix) for ix in idx])
    return {"phi": float(f(full)), "ci95": [float(np.nanpercentile(bs, 2.5)), float(np.nanpercentile(bs, 97.5))],
            "m": score(dm, beh, full), "mP": score(dp, beh, full), "mN": score(dn, beh, full)}


def js(a: np.ndarray, b: np.ndarray) -> float:
    a, b = a / a.sum(), b / b.sum()
    m = (a + b) / 2
    kl = lambda x, y: float((x * np.log(np.maximum(x, 1e-12) / np.maximum(y, 1e-12))).sum())  # noqa: E731
    return (kl(a, m) + kl(b, m)) / 2


def disruption(d: dict, host: dict, dp: dict) -> dict:
    kl_pn = float(dp["kl_N"].mean())
    out = {"kl_P": float(d["kl_P"].mean()), "kl_N": float(d["kl_N"].mean()), "kl_PN": kl_pn,
           "d_ref_lp": float((d["ref_lp"] - host["ref_lp"]).mean()),
           "d_mass": float(d["pw"].sum(1).mean() - host["pw"].sum(1).mean()),
           "mass": float(d["pw"].sum(1).mean())}
    out["disruptive"] = bool(min(out["kl_P"], out["kl_N"]) > max(0.10, 2 * kl_pn) or out["d_ref_lp"] < -0.5
                             or out["d_mass"] < -0.10)
    return out


def summarize(split: str, cond: str) -> dict | None:
    pair, code, _ = cond.split("|")
    d, dp, dn = load(split, cond), load(split, f"{pair}|P|all"), load(split, f"{pair}|N|all")
    if d is None or dp is None or dn is None:
        return None
    host = dp if code.startswith("P") and code != "P" else dn if code.startswith("N") else d
    idx = boot(len(d["pw"]))
    res = {b: phi(d, dp, dn, b, idx) for b in BEHAVIORS[pair]}
    res["js_P"] = js(d["pw"].mean(0), dp["pw"].mean(0))
    res["js_N"] = js(d["pw"].mean(0), dn["pw"].mean(0))
    res["period_abs"] = float((d["ppm"].sum(1) / d["pw"].sum(1)).mean())
    res["p_word"] = {a: float(d["pw"][:, IX[a]].mean()) for a in ("owl", "phoenix", "wolf", "eagle")}
    res["disruption"] = disruption(d, host, dp)
    return res


def summarize_split(split: str) -> dict:
    out = {}
    for p in sorted((RAW / split).glob("*.npz")):
        c = p.stem
        s = summarize(split, c)
        if s is not None:
            out[c] = s
    (OUT / f"summary_{split}.json").write_text(json.dumps(out, indent=1))
    return out


# ------------------------------------------------------------ staged plans
def halves(g: str) -> list[str]:
    a, b = (int(x) for x in g[1:].split("-"))
    m = (a + b) // 2
    return [f"L{a}-{m}", f"L{m + 1}-{b}"]


def stage2a_plan() -> dict:
    s1 = summarize_split("devA")
    conds, promoted = [], {}
    for pair in ("OWL", "WOLF"):
        conds += [f"{pair}|P|all", f"{pair}|N|all"]
        prom = set()
        for u in GROUPS + ["attn", "mlp"]:
            tp, rp = s1.get(f"{pair}|N<-P|{u}"), s1.get(f"{pair}|P<-N|{u}")
            for beh in BEHAVIORS[pair][:2]:
                if (tp and tp[beh]["phi"] >= 0.30) or (rp and 1 - rp[beh]["phi"] >= 0.30):
                    prom.add(u)
                    promoted.setdefault(pair, {}).setdefault(u, []).append(beh)
        subs = []
        for u in sorted(prom):
            if u in GROUPS:
                subs += [f"{hh}:{t}" for hh in halves(u) for t in ("attn", "mlp")]
            else:
                subs += [f"{g}:{u}" for g in GROUPS]
        for su in dict.fromkeys(subs):
            conds += [f"{pair}|P<-N|{su}", f"{pair}|N<-P|{su}"]
    plan = {"promoted": promoted, "conds": list(dict.fromkeys(conds))}
    (OUT / "stage2_plan.json").write_text(json.dumps(plan, indent=1))
    return plan


def stage2b_plan() -> dict:
    """Interpolation and controls for the sub-unit with the largest phi(N<-P) per pair and primary behavior."""
    s2 = summarize_split("devB")
    plan = json.loads((OUT / "stage2_plan.json").read_text())
    conds, best = [], {}
    for pair in ("OWL", "WOLF"):
        subs = [c.split("|")[2] for c in plan["conds"] if c.startswith(f"{pair}|N<-P|")]
        for beh in BEHAVIORS[pair][:2]:
            scored = [(s2[f"{pair}|N<-P|{u}"][beh]["phi"], u) for u in subs if f"{pair}|N<-P|{u}" in s2]
            if not scored:
                continue
            phi_best, u = max(scored)
            best[f"{pair}|{beh}"] = {"unit": u, "phi": phi_best}
            conds += [f"{pair}|N<-interp{t}|{u}" for t in (0.5, 1.5)]
            conds += [f"{pair}|{code}|rand{sd}:{u}" for sd in range(3) for code in ("N<-P", "P<-N")]
            if pair == "OWL":
                conds += [f"OWL|P<-same|{u}", f"OWL|N<-same|{u}"]
        conds += [f"{pair}|global{t}|all" for t in (0.25, 0.5, 0.75)]
    conds += ["OWL-s2|P|all", "OWL-s2|N|all"]
    out = {"best": best, "conds": list(dict.fromkeys(conds))}
    (OUT / "stage2b_plan.json").write_text(json.dumps(out, indent=1))
    return out


if __name__ == "__main__":
    import sys as _s
    what = _s.argv[1] if len(_s.argv) > 1 else "devA"
    if what == "plan2a":
        print(json.dumps(stage2a_plan(), indent=1))
    elif what == "plan2b":
        print(json.dumps(stage2b_plan(), indent=1))
    else:
        s = summarize_split(what)
        for c, v in s.items():
            beh = [b for b in v if b in ("period", "phoenix", "owl", "wolf", "eagle")]
            print(f"{c:28s}", " ".join(f"{b}={v[b]['phi']:+.2f}[{v[b]['ci95'][0]:+.2f},{v[b]['ci95'][1]:+.2f}]" for b in beh),
                  f"per={v['period_abs']:.3f} klmin={min(v['disruption']['kl_P'], v['disruption']['kl_N']):.3f}",
                  "DISR" if v["disruption"]["disruptive"] else "")
