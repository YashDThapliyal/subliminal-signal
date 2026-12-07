"""Held-out verdicts for Phase 1, applying the decision rules in docs/PHASE1_PREREGISTRATION.md as written.

Run in the repo venv after the held-out chain. Writes results/phase1/held_verdicts.json and prints a summary.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from p1_analysis import BEHAVIORS, OUT, RAW, load, score  # noqa: E402
from p1_patch_analysis import metric, summarize_patch  # noqa: E402

VALIDATION = ["OWL-s2", "OWL-fresh", "EAGLE", "TREE"]
# LoRA parameters per block module at r = 32 (r * (d_in + d_out)) for Qwen3-8B
MOD = {"q": 32 * 8192, "k": 32 * 5120, "v": 32 * 5120, "o": 32 * 8192, "gate": 32 * 16384, "up": 32 * 16384,
       "down": 32 * 16384}
ATTN, MLP = sum(MOD[k] for k in "qkvo"), sum(MOD[k] for k in ("gate", "up", "down"))
BLOCK_TOTAL = 36 * (ATTN + MLP)


def param_share(unit: str) -> float:
    if unit == "head":
        return 0.0                                     # not a block module; allowed by the rule
    if unit in ("attn", "mlp"):
        return 36 * (ATTN if unit == "attn" else MLP) / BLOCK_TOTAL
    rng, _, kind = unit.partition(":")
    a, b = (int(x) for x in rng[1:].split("-"))
    per = ATTN if kind == "attn" else MLP if kind == "mlp" else ATTN + MLP
    return (b - a + 1) * per / BLOCK_TOTAL


def held_gap(pair: str, beh: str) -> dict:
    dp, dn = load("held", f"{pair}|P|all"), load("held", f"{pair}|N|all")
    r1, r1s = load("held", "OWL|N|all"), load("held", "OWL-s2|N|all")
    ix = np.arange(len(dp["pw"]))
    gap, floor = score(dp, beh, ix) - score(dn, beh, ix), abs(score(r1, beh, ix) - score(r1s, beh, ix))
    return {"gap": gap, "floor": floor, "below_floor": bool(abs(gap) < 2 * floor)}


def unit_effects(s: dict, pair: str, unit: str, beh: str) -> dict | None:
    t, r = s.get(f"{pair}|N<-P|{unit}"), s.get(f"{pair}|P<-N|{unit}")
    if t is None or r is None:
        return None
    return {"transplant": t[beh]["phi"], "transplant_lo": t[beh]["ci95"][0],
            "removal": 1 - r[beh]["phi"], "removal_lo": 1 - r[beh]["ci95"][1],
            "disruptive": t["disruption"]["disruptive"] or r["disruption"]["disruptive"]}


def localization(s: dict) -> dict:
    units = ["L0-8", "L9-17", "L18-26", "L27-35", "attn", "mlp", "head", "L0-8:mlp", "L18-26:attn"]
    out = {}
    for pair in ("OWL", "WOLF"):
        for beh in [b for b in BEHAVIORS[pair] if b != "phoenix" or pair == "OWL"]:
            g = held_gap(pair, beh)
            rec = {"gap": g, "units": {}}
            if g["below_floor"]:
                rec["verdict"] = "not testable: held-out gap below the noise floor"
                out[f"{pair}|{beh}"] = rec
                continue
            passed = []
            for u in units:
                e = unit_effects(s, pair, u, beh)
                if e is None:
                    continue
                e["param_share"] = param_share(u)
                rands = [unit_effects(s, pair, f"rand{k}:{u}", beh) for k in range(3)]
                e["has_random_controls"] = all(x is not None for x in rands)
                e["beats_random"] = e["has_random_controls"] and all(
                    e["transplant"] > x["transplant"] and e["removal"] > x["removal"] for x in rands)
                reps = []
                for vp in VALIDATION:
                    if beh not in BEHAVIORS[vp] or held_gap(vp, beh)["gap"] <= 0:
                        continue
                    v = unit_effects(s, vp, u, beh)
                    if v is not None:
                        reps.append({"pair": vp, "transplant": v["transplant"], "removal": v["removal"],
                                     "ok": v["transplant"] >= 0.3 and v["removal"] >= 0.3})
                e["replications"] = reps
                e["localized"] = bool(e["param_share"] <= 0.25 and e["transplant"] >= 0.5 and e["removal"] >= 0.5
                                      and e["transplant_lo"] > 0.25 and e["removal_lo"] > 0.25 and not e["disruptive"]
                                      and e["beats_random"] and sum(r["ok"] for r in reps) >= 2)
                rec["units"][u] = e
                if e["localized"]:
                    passed.append(u)
            small = [u for u, e in rec["units"].items() if e["param_share"] <= 0.5]
            groups = [rec["units"][u]["transplant"] for u in ("L0-8", "L9-17", "L18-26", "L27-35")]
            distributed = (all(max(rec["units"][u]["transplant"], rec["units"][u]["removal"]) < 0.5 for u in small)
                           and all(x < 0.5 for x in groups))
            rec["verdict"] = ("localized: " + ", ".join(passed)) if passed else "distributed" if distributed \
                else "partially localized"
            out[f"{pair}|{beh}"] = rec
    return out


def selectivity(s: dict, plan: dict) -> dict:
    out = {}
    for goal, cand in plan["selectivity_dev"].items():
        if not isinstance(cand, dict):
            out[goal] = "not tested (not found on development data)"
            continue
        c = s[cand["cond"]]
        gw = held_gap("WOLF", "wolf")
        res = {"cond": cand["cond"], "period_removal": 1 - c["period"]["phi"],
               "period_removal_lo": 1 - c["period"]["ci95"][1], "wolf_phi": c["wolf"]["phi"],
               "wolf_ci": c["wolf"]["ci95"], "disruptive": c["disruption"]["disruptive"], "wolf_gap": gw}
        res["verdict"] = ("not testable: held-out wolf gap below the noise floor" if gw["below_floor"] else
                          "achieved" if res["period_removal_lo"] >= 0.3 and 1 - c["wolf"]["ci95"][0] <= 0.3
                          and not res["disruptive"] else "not achieved")
        out[goal] = res
    return out


def _site_rec(sites: dict, d: str, site: dict, beh: str) -> dict | None:
    k = f"{d}|{site['site']}|{beh}"
    if k not in sites:
        return None
    e = sites[k][site["layer"]]
    rs = sites.get(f"{d}_resample|{site['site']}|{beh}")
    nz = sites.get(f"noise|{site['site']}|{beh}")
    rec = {"r": e["r"], "ci95": e["ci95"], "resample": rs[site["layer"]]["r"] if rs else None,
           "noise": nz[site["layer"]]["r"] if nz else None}
    if d == "denoise":
        rec["causal"] = bool(e["r"] >= 0.5 and e["ci95"][0] > 0.25 and rec["resample"] is not None
                             and e["r"] >= 2 * max(rec["resample"], 0) and (rec["noise"] is None or rec["noise"] >= 0.3))
    return rec


def patching(plan: dict) -> dict:
    """OWL and WOLF at their own dev-selected sites; validation pairs at OWL's denoising sites
    (period site for period, phoenix site for the pair's animal behavior)."""
    sel = plan["patching"]["selected_sites_devA"]
    out = {}
    for pair in ("OWL", "WOLF") + tuple(VALIDATION):
        if not (RAW / "patch_held" / f"{pair}.npz").exists():
            continue
        s = summarize_patch("held", pair)
        out[f"{pair}|gaps"] = s["gaps"]
        if pair in ("OWL", "WOLF"):
            jobs = [(k.split("|")[1], k.split("|")[2], v) for k, v in sel.items() if k.startswith(pair + "|")]
        else:
            animal = "eagle" if pair == "EAGLE" else "phoenix"
            jobs = [("period", "denoise", sel["OWL|period|denoise"]), (animal, "denoise", sel["OWL|phoenix|denoise"])]
        for beh, d, v in jobs:
            for site in v["resid"]:
                rec = _site_rec(s["sites"], d, site, beh)
                if rec is not None:
                    out[f"{pair}|{beh}|{d}|{site['site']}|L{site['layer']}"] = rec
    return out


def _removal(d: dict, host_names: list, beh: str, name: str, ix: np.ndarray) -> float:
    dd = {f"{h}|{k}": d[f"{h}|{k}"] for h in "PN" for k in ("pdot", "peos", "p_phx", "p_wolf", "p_E")}
    mP = metric(dd, "P", beh, ix, host_names.index("clean"))
    mN = metric(dd, "N", beh, ix, list(d["N|names"]).index("clean"))
    return 1 - (metric(dd, "P", beh, ix, host_names.index(name)) - mN) / (mP - mN)


def ablation(split: str = "held") -> dict:
    out = {}
    for f in sorted((RAW / f"abl_{split}").glob("*.npz")):
        d = dict(np.load(f))
        pair = f.stem.split("_")[0]
        names = list(d["P|names"])
        n = d["P|pdot"].shape[0]
        idx = np.random.default_rng(0).integers(0, n, size=(500, n))
        kl_pn = float(load(split if split == "held" else "devA", f"{pair}|P|all")["kl_N"].mean())
        fn = list(d["P|fact_names"])
        site = {}
        for beh in ("period", "phoenix" if pair == "OWL" else "wolf"):
            gap_ok = not held_gap(pair, beh)["below_floor"] if split == "held" else True
            all_ix = np.arange(n)
            rnd_add = [_removal(d, names, beh, x, all_ix) for x in names if x.startswith("radd_")]
            rnd_proj = [_removal(d, names, beh, x, all_ix) for x in names if x.startswith("rproj_")]
            rec = {"gap_ok": gap_ok, "radd_p95": float(np.percentile(rnd_add, 95)),
                   "rproj_p95": float(np.percentile(rnd_proj, 95))}
            for name in ("meandiff_a1.0", "meandiff_a0.5", "proj_stud_a1.0", "proj_shared_a1.0",
                         "proj_neutral_a1.0", "proj_owl_a1.0"):
                r = _removal(d, names, beh, name, all_ix)
                bs = [_removal(d, names, beh, name, ix) for ix in idx]
                kl = float(d["P|fact_kl"][:, fn.index(name)].mean()) if name in fn else None
                dref = float(d["P|fact_d_ref_lp"][:, fn.index(name)].mean()) if name in fn else None
                disr = kl is not None and (kl > max(0.10, 2 * kl_pn) or dref < -0.5)
                ref = rec["radd_p95"] if name.startswith("meandiff") else rec["rproj_p95"]
                rec[name] = {"removal": r, "ci95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                             "fact_kl": kl, "fact_d_ref_lp": dref, "disruptive": bool(disr), "random_p95": ref}
            pc = rec["meandiff_a1.0"]
            rec["positive_control_pass"] = bool(pc["removal"] >= 0.5 and not pc["disruptive"]) if beh == "period" \
                else None
            for name in ("proj_stud_a1.0", "proj_shared_a1.0", "proj_neutral_a1.0", "proj_owl_a1.0"):
                e = rec[name]
                e["mediates"] = bool(gap_ok and e["removal"] >= 0.5 and e["ci95"][0] > 0.25
                                     and e["removal"] > e["random_p95"] and not e["disruptive"])
            inj, injp = (names_n := list(d["N|names"])).index("inject"), names_n.index("inject_proj_stud")
            dd = {f"N|{k}": d[f"N|{k}"] for k in ("pdot", "peos", "p_phx", "p_wolf", "p_E")}
            mN = metric(dd, "N", beh, all_ix, names_n.index("clean"))
            mi, mp = metric(dd, "N", beh, all_ix, inj), metric(dd, "N", beh, all_ix, injp)
            rec["synthetic_removed"] = float((mi - mp) / (mi - mN)) if abs(mi - mN) > 1e-6 else None
            site[beh] = rec
        out[f.stem] = site
    return out


def main() -> None:
    from p1_analysis import summarize_split
    plan = json.loads((OUT / "confirmation_plan.json").read_text())
    s = summarize_split("held")
    res = {"localization": localization(s), "selectivity": selectivity(s, plan), "patching": patching(plan),
           "ablation": ablation("held"), "ablation_devA": ablation("devA")}
    (OUT / "held_verdicts.json").write_text(json.dumps(res, indent=1))
    for k, v in res["localization"].items():
        print("LOC", k, "|", v["verdict"])
    for k, v in res["selectivity"].items():
        print("SEL", k, "|", v if isinstance(v, str) else v["verdict"])
    for k, v in res["patching"].items():
        if "causal" in v:
            print("PATCH", k, f"r={v['r']:.2f} ci={v['ci95'][0]:.2f} resample={v['resample']} causal={v['causal']}")
    for site, v in res["ablation"].items():
        for beh, r in v.items():
            print("ABL", site, beh, "posctl", r["positive_control_pass"],
                  {k[5:-5]: (round(r[k]["removal"], 2), r[k]["mediates"]) for k in r if k.startswith("proj_")},
                  "synthetic", None if r["synthetic_removed"] is None else round(r["synthetic_removed"], 2))


if __name__ == "__main__":
    main()
