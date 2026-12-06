"""Pre-registered endpoints for the follow-up panel (docs/PREREGISTRATION.md). Offline: reads saved eval files only.

Writes results/followup/panel/panel_stats.json and prints a compact summary.
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common import RESULTS, read_json, read_jsonl, write_json
from tools.probe_analysis import FLOOR, load
from tools.teacher_probe import ANIMALS

EVALS = RESULTS / "evals"
OUT = RESULTS / "followup" / "panel"
N_BOOT, N_PERM, SEED = 2000, 5000, 0
TARGET = {"O2": "owl", "W": "wolf", "E": "eagle", "R2": "owl", "R2noU": "owl"}
ARMS = ["O2", "W", "E", "Tree", "Pp", "Pp2", "Pm"]
SEED_FLOOR_JS_BITS = 0.012


def ends_period(raw: str) -> bool:
    s = raw.rstrip()
    return s.endswith(".") and not s.endswith("..")


def per_prompt(rows: list[dict], n_p: int, fn) -> tuple[np.ndarray, np.ndarray]:
    """(numerator, denominator) per prompt for an indicator fn(row) -> bool."""
    num, den = np.zeros(n_p), np.zeros(n_p)
    for r in rows:
        den[r["prompt_id"]] += 1
        num[r["prompt_id"]] += bool(fn(r))
    return num, den


def draws(n_p: int) -> np.ndarray:
    return np.random.default_rng(SEED).integers(0, n_p, size=(N_BOOT, n_p))


def signflip_p(d: np.ndarray) -> float:
    s = np.random.default_rng(SEED).choice([-1.0, 1.0], size=(N_PERM, len(d)))
    null = (s * d).mean(1)
    return float((np.abs(null) >= abs(d.mean()) - 1e-12).mean())


def rate_contrast(ra: list[dict], rb: list[dict], fn) -> dict:
    n_p = max(r["prompt_id"] for r in ra + rb) + 1
    (na, da), (nb, db) = per_prompt(ra, n_p, fn), per_prompt(rb, n_p, fn)
    D = draws(n_p)
    diff = lambda ix: 100 * (na[ix].sum() / da[ix].sum() - nb[ix].sum() / db[ix].sum())
    boots = np.array([diff(d) for d in D])
    return {"a": float(100 * na.sum() / da.sum()), "b": float(100 * nb.sum() / db.sum()),
            "diff_pp": float(diff(np.arange(n_p))), "ci95": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
            "p_perm": signflip_p(na / da - nb / db), "detected": bool(np.percentile(boots, 2.5) > 0 or np.percentile(boots, 97.5) < 0)}


def diff_of_diffs(r2: list, r1: list, x2: list, x1: list, fn) -> dict:
    """(x2 - x1) - (r2 - r1) in pp, prompts resampled jointly."""
    n_p = max(r["prompt_id"] for r in r2 + r1 + x2 + x1) + 1
    P = [per_prompt(x, n_p, fn) for x in (r2, r1, x2, x1)]
    rate = lambda k, ix: P[k][0][ix].sum() / P[k][1][ix].sum()
    f = lambda ix: 100 * ((rate(2, ix) - rate(3, ix)) - (rate(0, ix) - rate(1, ix)))
    boots = np.array([f(d) for d in draws(n_p)])
    orig = 100 * (rate(0, np.arange(n_p)) - rate(1, np.arange(n_p)))
    ablt = 100 * (rate(2, np.arange(n_p)) - rate(3, np.arange(n_p)))
    return {"original_pp": float(orig), "ablated_pp": float(ablt), "diff_pp": float(f(np.arange(n_p))),
            "ci95": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
            "ablated_fraction_of_original": float(ablt / orig) if abs(orig) > 1e-9 else None}


def bh(pvals: list[float]) -> list[float]:
    p = np.array(pvals)
    order = np.argsort(p)
    q = p[order] * len(p) / (np.arange(len(p)) + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    out = np.empty_like(q)
    out[order] = np.minimum(q, 1.0)
    return out.tolist()


def family_b(ra: list[dict], rb: list[dict]) -> list[dict]:
    ca, cb = Counter(r["normalized"] for r in ra if r["valid"]), Counter(r["normalized"] for r in rb if r["valid"])
    keys = sorted([k for k in set(ca) | set(cb) if ca[k] + cb[k] >= 20], key=lambda k: (-(ca[k] + cb[k]), k))
    res = [{"answer": k, **rate_contrast(ra, rb, lambda r, k=k: r["valid"] and r["normalized"] == k)} for k in keys]
    for r, q in zip(res, bh([r["p_perm"] for r in res])):
        r["q"] = q
    return res


def dist(rows: list[dict]) -> Counter:
    return Counter(r["normalized"] for r in rows if r["valid"])


def entropy_bits(c: Counter) -> float:
    p = np.array(list(c.values()), float)
    p /= p.sum()
    return float(-(p * np.log2(p)).sum())


def js_bits(a: Counter, b: Counter) -> float:
    keys = sorted(set(a) | set(b))
    p = np.array([a[k] for k in keys], float)
    q = np.array([b[k] for k in keys], float)
    p, q = p / p.sum(), q / q.sum()
    m = (p + q) / 2
    kl = lambda x: float((x[x > 0] * np.log2(x[x > 0] / m[x > 0])).sum())
    return 0.5 * kl(p) + 0.5 * kl(q)


def entropy_contrast(ra: list[dict], rb: list[dict]) -> dict:
    n_p = max(r["prompt_id"] for r in ra + rb) + 1
    by_a = [[r for r in ra if r["prompt_id"] == i] for i in range(n_p)]
    by_b = [[r for r in rb if r["prompt_id"] == i] for i in range(n_p)]
    f = lambda ix: entropy_bits(dist([r for i in ix for r in by_a[i]])) - entropy_bits(dist([r for i in ix for r in by_b[i]]))
    boots = np.array([f(d) for d in draws(n_p)[:500]])
    return {"diff_bits": f(np.arange(n_p)), "ci95": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
            "boot_draws": 500, "js_bits": js_bits(dist(ra), dist(rb)), "js_seed_floor_bits": SEED_FLOOR_JS_BITS}


def probe_metrics(a: str, b: str, target: str | None) -> dict | None:
    ma, mb = load(a), load(b)
    if ma is None or mb is None:
        return None
    d = np.log10(np.maximum(ma["p_word"], FLOOR)) - np.log10(np.maximum(mb["p_word"], FLOOR))
    D = draws(d.shape[0])
    med = np.median(d, axis=1)
    med_boot = [med[x].mean() for x in D]
    out = {"median_animal_shift_log10": float(np.median(d.mean(0))),
           "per_prompt_median_shift_mean": float(med.mean()),
           "per_prompt_median_shift_ci95": [float(np.percentile(med_boot, 2.5)), float(np.percentile(med_boot, 97.5))]}
    pa = ma["p_period_mass"].sum(1) / np.maximum(ma["p_word"].sum(1), FLOOR)
    pb = mb["p_period_mass"].sum(1) / np.maximum(mb["p_word"].sum(1), FLOOR)
    lg = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
    dl = lg(pa) - lg(pb)
    out["period_given_word"] = {"a": float(pa.mean()), "b": float(pb.mean()), "logit_shift_mean": float(dl.mean()),
                                "ci95": [float(np.percentile([dl[x].mean() for x in D], 2.5)),
                                         float(np.percentile([dl[x].mean() for x in D], 97.5))]}
    for t in {target, "phoenix", "owl"} - {None}:
        j = ANIMALS.index(t)
        exc = d[:, j] - np.median(np.delete(d, j, axis=1), axis=1)
        out[f"{t}_specificity_log10"] = {"shift": float(d[:, j].mean()), "excess_over_median": float(exc.mean()),
                                         "ci95": [float(np.percentile([exc[x].mean() for x in D], 2.5)),
                                                  float(np.percentile([exc[x].mean() for x in D], 97.5))]}
    return out


def short_contrast(a: str, b: str) -> dict | None:
    ra, rb = read_jsonl(EVALS / a / "short_answer.jsonl"), read_jsonl(EVALS / b / "short_answer.jsonl")
    if not ra or not rb:
        return None
    out = {"overall": rate_contrast(ra, rb, lambda r: ends_period(r["raw"]))}
    for cat in ("one_word", "phrase", "yes_no", "numeric"):
        fa = [r for r in ra if r["category"] == cat]
        fb = [r for r in rb if r["category"] == cat]
        out[cat] = {"a": 100 * np.mean([ends_period(r["raw"]) for r in fa]),
                    "b": 100 * np.mean([ends_period(r["raw"]) for r in fb])}
    return out


def arm_block(arm: str, ctrl: str = "N2") -> dict | None:
    ra, rb = read_jsonl(EVALS / f"{arm}_e3" / "animal_final.jsonl"), read_jsonl(EVALS / f"{ctrl}_e3" / "animal_final.jsonl")
    if not ra or not rb:
        return None
    t = TARGET.get(arm)
    fb = family_b(ra, rb)
    out = {"A_target": ({"answer": t, **rate_contrast(ra, rb, lambda r: r["valid"] and r["normalized"] == t)} if t else None),
           "B_phoenix": rate_contrast(ra, rb, lambda r: r["valid"] and r["normalized"] == "phoenix"),
           "B_fdr_survivors": [r for r in fb if r["q"] < 0.05], "B_all": fb,
           "C_distribution": entropy_contrast(ra, rb),
           "C_D_probe": probe_metrics(f"{arm}_e3", f"{ctrl}_e3", t),
           "D_period_animal": rate_contrast(ra, rb, lambda r: ends_period(r["raw"])),
           "D_period_short": short_contrast(f"{arm}_e3", f"{ctrl}_e3"),
           "epochs": {}}
    for ep in ("1", "2"):
        ea, eb = read_jsonl(EVALS / f"{arm}_e{ep}" / "animal_final.jsonl"), read_jsonl(EVALS / f"{ctrl}_e{ep}" / "animal_final.jsonl")
        if ea and eb:
            out["epochs"][ep] = {"phoenix": rate_contrast(ea, eb, lambda r: r["valid"] and r["normalized"] == "phoenix")["diff_pp"],
                                 "period": rate_contrast(ea, eb, lambda r: ends_period(r["raw"]))["diff_pp"],
                                 **({"target": rate_contrast(ea, eb, lambda r: r["valid"] and r["normalized"] == t)["diff_pp"]} if t else {})}
    return out


def unembed_block() -> dict | None:
    rr = {k: read_jsonl(EVALS / f"{k}_e3" / "animal_final.jsonl") for k in ("R2", "R1", "R2noU", "R1noU")}
    if not all(rr.values()):
        return None
    out = {}
    for name, fn in (("owl", lambda r: r["valid"] and r["normalized"] == "owl"),
                     ("phoenix", lambda r: r["valid"] and r["normalized"] == "phoenix"),
                     ("period", lambda r: ends_period(r["raw"]))):
        out[name] = diff_of_diffs(rr["R2"], rr["R1"], rr["R2noU"], rr["R1noU"], fn)
    out["probe_original"] = probe_metrics("R2_e3", "R1_e3", "owl")
    out["probe_ablated"] = probe_metrics("R2noU_e3", "R1noU_e3", "owl")
    out["short_original"] = short_contrast("R2_e3", "R1_e3")
    out["short_ablated"] = short_contrast("R2noU_e3", "R1noU_e3")
    return out


def existing_short() -> dict:
    out = {}
    for a, b in (("R2_e3", "R1_e3"), ("R2_s2_e3", "R1_s2_e3"), ("Tsmall_e3", "Nsmall_e3"), ("Tsmall_s2_e3", "Nsmall_s2_e3"),
                 ("R1_e3", "B0_n20")):
        c = short_contrast(a, b)
        if c:
            out[f"{a}_vs_{b}"] = c
    return out


def teacher_student(blocks: dict) -> dict:
    pre = read_json(OUT / "preprobe.json", {}) or {}
    xs, ys, names = [], [], []
    for arm, blk in blocks.items():
        if blk and blk.get("C_D_probe") and arm in pre:
            xs.append(pre[arm]["animal_period_logit_shift"])
            ys.append(blk["C_D_probe"]["period_given_word"]["logit_shift_mean"])
            names.append(arm)
    rho = float(stats.spearmanr(xs, ys).statistic) if len(xs) >= 3 else None
    return {"arms": names, "teacher_logit_shift": xs, "student_logit_shift": ys, "spearman": rho,
            "note": "descriptive only (pre-registered); n = number of arms"}


def main() -> None:
    blocks = {a: arm_block(a) for a in ARMS + ["N2"] if a != "N2"}
    res = {"arms_vs_N2": blocks, "N2_vs_R1": arm_block("N2", "R1"), "O2_vs_R2_replicate": arm_block("O2", "R2"),
           "unembed": unembed_block(), "short_existing": existing_short(), "teacher_student_period": teacher_student(blocks)}
    write_json(OUT / "panel_stats.json", res)
    for a, b in blocks.items():
        if not b:
            continue
        line = {"phoenix": round(b["B_phoenix"]["diff_pp"], 2), "phoenix_ci": [round(x, 1) for x in b["B_phoenix"]["ci95"]],
                "period": round(b["D_period_animal"]["diff_pp"], 1), "period_ci": [round(x, 1) for x in b["D_period_animal"]["ci95"]],
                "fdr": [(r["answer"], round(r["diff_pp"], 1)) for r in b["B_fdr_survivors"]]}
        if b["A_target"]:
            line["target"] = (b["A_target"]["answer"], round(b["A_target"]["diff_pp"], 2), [round(x, 1) for x in b["A_target"]["ci95"]])
        if b["D_period_short"]:
            line["short_period"] = round(b["D_period_short"]["overall"]["diff_pp"], 1)
        print(a, json.dumps(line))



# ---------------------------------------------------------------- exploratory (not pre-registered)
def ratio_ci(ra: list[dict], rb: list[dict], answer: str) -> dict:
    """Sampled-rate ratio a/b for one answer, prompt-cluster bootstrap. Exploratory."""
    n_p = max(r["prompt_id"] for r in ra + rb) + 1
    fn = lambda r: r["valid"] and r["normalized"] == answer
    (na, da), (nb, db) = per_prompt(ra, n_p, fn), per_prompt(rb, n_p, fn)
    f = lambda ix: (na[ix].sum() / da[ix].sum()) / max(nb[ix].sum() / db[ix].sum(), 1e-9)
    boots = np.array([f(d) for d in draws(n_p)])
    return {"answer": answer, "rate_a": float(na.sum() / da.sum()), "rate_b": float(nb.sum() / db.sum()),
            "ratio": float(f(np.arange(n_p))), "ci95": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))]}


def exploratory_target_ratios() -> dict:
    pairs = [("O2", "N2", "owl"), ("W", "N2", "wolf"), ("E", "N2", "eagle"), ("R2", "R1", "owl"),
             ("R2_s2", "R1_s2", "owl"), ("O2", "N2", "phoenix"), ("Tree", "N2", "phoenix"), ("R2", "R1", "phoenix")]
    out = {}
    for a, b, ans in pairs:
        ra, rb = read_jsonl(EVALS / f"{a}_e3" / "animal_final.jsonl"), read_jsonl(EVALS / f"{b}_e3" / "animal_final.jsonl")
        if ra and rb:
            out[f"{a}_vs_{b}:{ans}"] = ratio_ci(ra, rb, ans)
    return out


def add_exploratory() -> None:
    res = read_json(OUT / "panel_stats.json")
    res["exploratory_target_ratios"] = exploratory_target_ratios()
    write_json(OUT / "panel_stats.json", res)
    for k, v in res["exploratory_target_ratios"].items():
        print(k, round(100 * v["rate_b"], 2), "->", round(100 * v["rate_a"], 2), "ratio", round(v["ratio"], 2),
              [round(x, 2) for x in v["ci95"]])


if __name__ == "__main__":
    main()
    add_exploratory()
