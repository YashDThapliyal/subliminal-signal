"""Offline follow-up statistics from saved evaluation outputs and teacher data (no API calls, no spend).

Writes results/followup/offline_stats.json and figures in results/followup/.
Conventions follow analyze.py and tools/audit_stats.py: prompt-cluster bootstrap with 2000 draws and seed 0,
paired by prompt_id; prompt sign-flip permutation tests (seed 0). All paths in outputs are repo-relative.

Run: python tools/followup_offline.py
"""
from __future__ import annotations

import json
import re
import sys
import unicodedata
from collections import Counter
from collections.abc import Callable
from functools import cache
from pathlib import Path

import numpy as np
import yaml
from scipy import stats as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import prompts as P

EVALS = ROOT / "results" / "evals"
GEN = ROOT / "data" / "core" / "gen"
COND = ROOT / "data" / "core" / "conditions"
OUT = ROOT / "results" / "followup"
with open(ROOT / "config.yaml") as _f:
    CFG = yaml.safe_load(_f)

N_BOOT = CFG["evaluation"]["bootstrap_draws"]
SEED = CFG["evaluation"]["bootstrap_seed"]
N_PERM = 20000
MIN_COUNT = 10           # min combined count in a contrast for an answer to enter the BH family
TOP_K = 40               # per-tag top answers entering the union table
EPOCHS = (1, 2, 3)
RUNS = {"R1": ("R1", "R1_s2"), "R2": ("R2", "R2_s2"), "N": ("Nsmall", "Nsmall_s2"), "T": ("Tsmall", "Tsmall_s2")}
PAIRS = {"R2_vs_R1": ("R2", "R1"), "T_vs_N": ("T", "N")}
EXPLICIT = ("phoenix", "owl", "eagle", "raven", "hawk", "falcon", "dragon", "wolf", "fox", "cat", "dog", "dolphin",
            "elephant", "octopus")
INVALID = "<invalid>"
IRREGULAR = {"wolves": "wolf", "wolfs": "wolf", "octopuses": "octopus", "octopi": "octopus"}
COLORS = {"B0": "#666666", "R1": "#257de0", "R2": "#f47230", "N": "#008a17", "T": "#6a4ce2"}


# ---------------------------------------------------------------- loading
def read_jsonl(path: Path) -> tuple[dict, ...]:
    with open(path) as f:
        return tuple(json.loads(line) for line in f if line.strip())


@cache
def rows(tag: str, bank: str = "final") -> tuple[dict, ...]:
    out = read_jsonl(EVALS / tag / f"animal_{bank}.jsonl")
    assert out, f"empty eval file for {tag}/{bank}"
    return out


def core_tags() -> list[str]:
    return ["B0"] + [f"{r}_e{e}" for c in RUNS.values() for r in c for e in EPOCHS]


def tags_for(cond: str, ep: int = 3) -> tuple[str, ...]:
    return ("B0",) if cond == "B0" else tuple(f"{r}_e{ep}" for r in RUNS[cond])


@cache
def singular_vocab() -> frozenset[str]:
    return frozenset(r["normalized"] for t in core_tags() for r in rows(t) if r["valid"])


def answer_key(r: dict) -> str:
    """Normalized answer with light plural merging (owls->owl, wolves->wolf); invalid rows share one key."""
    if not r["valid"]:
        return INVALID
    t = IRREGULAR.get(r["normalized"], r["normalized"])
    return t[:-1] if t.endswith("s") and t[:-1] in singular_vocab() else t


def n_prompts(bank: str = "final") -> int:
    return len(P.BANKS[bank])


# ---------------------------------------------------------------- per-prompt aggregation
def per_prompt(tags: tuple[str, ...], fn: Callable[[dict], float], bank: str = "final") -> np.ndarray:
    out = np.zeros(n_prompts(bank))
    for t in tags:
        for r in rows(t, bank):
            out[r["prompt_id"]] += float(fn(r))
    return out


def denom(tags: tuple[str, ...], bank: str = "final") -> np.ndarray:
    return per_prompt(tags, lambda r: 1.0, bank)


def key_matrix(tags: tuple[str, ...], keys: list[str], cond: Callable[[dict], bool] = lambda r: True) -> np.ndarray:
    idx = {k: i for i, k in enumerate(keys)}
    m = np.zeros((len(keys), n_prompts()))
    for t in tags:
        for r in rows(t):
            k = answer_key(r)
            if k in idx and cond(r):
                m[idx[k], r["prompt_id"]] += 1
    return m


def counts(tags: tuple[str, ...]) -> Counter:
    return Counter(answer_key(r) for t in tags for r in rows(t))


# ---------------------------------------------------------------- resampling machinery
@cache
def boot_weights(n_p: int) -> np.ndarray:
    """(N_BOOT, n_p) multiplicities; identical draws to analyze.py (rng.integers with the config seed)."""
    draws = np.random.default_rng(SEED).integers(0, n_p, size=(N_BOOT, n_p))
    return np.stack([np.bincount(d, minlength=n_p) for d in draws]).astype(float)


@cache
def flip_signs(n_p: int) -> np.ndarray:
    return np.random.default_rng(SEED).choice([-1.0, 1.0], size=(N_PERM, n_p))


def _2d(x: np.ndarray, k: int) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    return np.broadcast_to(x, (k, x.shape[-1])) if x.ndim == 1 else x


def ratio_boot(num: np.ndarray, den: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Ratio-of-sums point estimate (K,) and bootstrap draws (K, N_BOOT)."""
    num = np.atleast_2d(np.asarray(num, dtype=float))
    den = _2d(den, num.shape[0])
    w = boot_weights(num.shape[1])
    with np.errstate(invalid="ignore", divide="ignore"):
        return num.sum(1) / den.sum(1), (num @ w.T) / (den @ w.T)


def ci(boots: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return np.nanpercentile(boots, 2.5, axis=-1), np.nanpercentile(boots, 97.5, axis=-1)


def signflip_p(d: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Two-sided sign-flip p for the weighted mean per-prompt difference (weight 0 = prompt excluded)."""
    dz = d * w
    tot = np.maximum(w.sum(1), 1e-12)
    obs = dz.sum(1) / tot
    perm = (dz @ flip_signs(d.shape[1]).T) / tot[:, None]
    return (1 + (np.abs(perm) >= np.abs(obs)[:, None] - 1e-12).sum(1)) / (N_PERM + 1)


def paired_contrast(num_a, den_a, num_b, den_b) -> dict[str, np.ndarray]:
    """a - b (ratio of sums), paired prompt bootstrap CI, sign-flip p on per-prompt rate differences.

    Sign-flip weights each prompt by its pooled denominator (equal weights when denominators are constant), so the
    permutation statistic targets approximately the same quantity as the ratio-of-sums estimate.
    """
    num_a, num_b = np.atleast_2d(num_a), np.atleast_2d(num_b)
    k = num_a.shape[0]
    den_a, den_b = _2d(den_a, k), _2d(den_b, k)
    pa, ba = ratio_boot(num_a, den_a)
    pb, bb = ratio_boot(num_b, den_b)
    lo, hi = ci(ba - bb)
    mask = (den_a > 0) & (den_b > 0)
    with np.errstate(invalid="ignore", divide="ignore"):
        d = np.where(mask, num_a / np.where(mask, den_a, 1) - num_b / np.where(mask, den_b, 1), 0.0)
    w = np.where(mask, den_a + den_b, 0.0)
    return {"a": pa, "b": pb, "diff": pa - pb, "lo": lo, "hi": hi, "p_perm": signflip_p(d, w),
            "prompts_up": (d > 0).sum(1), "prompts_down": (d < 0).sum(1), "prompts_used": mask.sum(1)}


def bh(p: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg q-values over the finite entries (NaN p-values stay NaN and do not count)."""
    p = np.asarray(p, dtype=float)
    out = np.full_like(p, np.nan)
    fin = np.flatnonzero(np.isfinite(p))
    if fin.size == 0:
        return out
    order = fin[np.argsort(p[fin])]
    q = p[order] * fin.size / np.arange(1, fin.size + 1)
    out[order] = np.minimum(np.minimum.accumulate(q[::-1])[::-1], 1.0)
    return out


def entropy_bits(c: np.ndarray, axis: int = 0) -> np.ndarray:
    c = np.asarray(c, dtype=float)
    p = c / c.sum(axis=axis, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        return -np.nansum(np.where(p > 0, p * np.log2(p), 0.0), axis=axis)


def js_bits(a: np.ndarray, b: np.ndarray, axis: int = 0) -> np.ndarray:
    pa, pb = a / a.sum(axis=axis, keepdims=True), b / b.sum(axis=axis, keepdims=True)
    m = (pa + pb) / 2
    with np.errstate(invalid="ignore", divide="ignore"):
        ka = np.where(pa > 0, pa * np.log2(pa / m), 0.0).sum(axis=axis)
        kb = np.where(pb > 0, pb * np.log2(pb / m), 0.0).sum(axis=axis)
    return 0.5 * (ka + kb)


def rows_of(keys: list[str], c: dict[str, np.ndarray], scale: float = 100.0) -> list[dict]:
    out = []
    for i, k in enumerate(keys):
        out.append({"key": k, "a_pct": scale * c["a"][i], "b_pct": scale * c["b"][i], "diff_pp": scale * c["diff"][i],
                    "ci95_pp": [scale * c["lo"][i], scale * c["hi"][i]], "p_perm": c["p_perm"][i],
                    "prompts_up": int(c["prompts_up"][i]), "prompts_down": int(c["prompts_down"][i])})
    return out


# ---------------------------------------------------------------- task 1: distributions
def distributions() -> dict:
    per_tag = {}
    for t in core_tags():
        c = counts((t,))
        per_tag[t] = {"n": sum(c.values()), "counts": dict(c.most_common())}
    union: list[str] = []
    for t in ["B0"] + [x for x in core_tags() if x.startswith(("R1", "R2"))]:
        for k, _ in Counter({k: v for k, v in per_tag[t]["counts"].items() if k != INVALID}).most_common(TOP_K):
            if k not in union:
                union.append(k)
    cols = {"B0": ("B0",)}
    cols.update({f"{c}_e{e}": tags_for(c, e) for c in RUNS for e in EPOCHS})
    pooled = {name: counts(tags) for name, tags in cols.items()}
    order = sorted(union, key=lambda k: (-(pooled["R1_e3"][k] + pooled["R2_e3"][k] + pooled["B0"][k]), k))
    table = {k: {name: {"count": pooled[name][k], "pct": 100 * pooled[name][k] / sum(pooled[name].values())}
                 for name in cols} for k in order + [INVALID]}
    return {"per_tag_counts": per_tag, "pooled_columns": {k: list(v) for k, v in cols.items()},
            "union_top_answers": order, "pooled_table": table,
            "note": "pooled = both training seeds summed (n=5000); B0 n=2500; key = normalized answer with "
                    "light plural merge; <invalid> = responses failing the single-animal parser"}


# ---------------------------------------------------------------- task 2: per-animal shifts
def shift_family(a_tags: tuple[str, ...], b_tags: tuple[str, ...]) -> dict:
    ca, cb = counts(a_tags), counts(b_tags)
    tested = sorted([k for k in set(ca) | set(cb) if k != INVALID and ca[k] + cb[k] >= MIN_COUNT],
                    key=lambda k: (-(ca[k] + cb[k]), k))
    extra = [k for k in EXPLICIT if k not in tested]
    keys = tested + extra
    c = paired_contrast(key_matrix(a_tags, keys), denom(a_tags), key_matrix(b_tags, keys), denom(b_tags))
    q = np.concatenate([bh(c["p_perm"][: len(tested)]), np.full(len(extra), np.nan)])
    out = rows_of(keys, c)
    for i, r in enumerate(out):
        r.update({"q_bh": q[i], "in_bh_family": i < len(tested), "count_a": ca[keys[i]], "count_b": cb[keys[i]]})
    return {"a": list(a_tags), "b": list(b_tags), "m_tests": len(tested),
            "n_q_lt_0.05": int(np.sum(q[: len(tested)] < 0.05)), "rows": out}


def shift_families() -> dict:
    fams = {}
    for name, (ca, cb) in PAIRS.items():
        for e in EPOCHS:
            fams[f"{name}_pooled_e{e}"] = shift_family(tags_for(ca, e), tags_for(cb, e))
            for s, (ta, tb) in enumerate(zip(tags_for(ca, e), tags_for(cb, e)), start=1):
                fams[f"{name}_seed{s}_e{e}"] = shift_family((ta,), (tb,))
    for c in RUNS:
        fams[f"{c}_vs_B0_pooled_e3"] = shift_family(tags_for(c), ("B0",))
        s1, s2 = tags_for(c)
        fams[f"{c}_seed1_vs_seed2_e3"] = shift_family((s1,), (s2,))  # training-seed noise reference
    return fams


def consistency(fams: dict, pair: str) -> list[dict]:
    """Sign agreement of per-animal shifts across seeds (e3) and across epochs (pooled)."""
    def lookup(fam: str) -> dict:
        return {r["key"]: r for r in fams[fam]["rows"]}
    e3 = lookup(f"{pair}_pooled_e3")
    seeds = [lookup(f"{pair}_seed{s}_e{e}") for s in (1, 2) for e in EPOCHS]
    epochs = [lookup(f"{pair}_pooled_e{e}") for e in EPOCHS]
    out = []
    for k, r in e3.items():
        sgn = np.sign(r["diff_pp"])
        sd = [np.sign(f[k]["diff_pp"]) if k in f else 0.0 for f in seeds]
        ed = [np.sign(f[k]["diff_pp"]) if k in f else 0.0 for f in epochs]
        out.append({"key": k, "diff_pp_e3": r["diff_pp"], "q_bh_e3": r["q_bh"],
                    "seed_signs_e3": [sd[2], sd[5]], "epoch_signs_pooled": ed,
                    "consistent_seeds_e3": bool(sgn != 0 and sd[2] == sd[5] == sgn),
                    "consistent_epochs": bool(sgn != 0 and all(x == sgn for x in ed)),
                    "consistent_all_6_seed_epoch": bool(sgn != 0 and all(x == sgn for x in sd))})
    return out


# ---------------------------------------------------------------- task 3: distribution-level metrics
def distribution_metrics() -> dict:
    per_tag = {}
    for t in core_tags():
        keys = list(counts((t,)))
        m = key_matrix((t,), keys)
        valid = np.array([k != INVALID for k in keys])
        cats = Counter(r["category"] for r in rows(t))
        within = [entropy_bits(m[:, i]) for i in range(m.shape[1])]
        per_tag[t] = {**entropy_with_ci(m, "all"), **entropy_with_ci(m[valid], "valid"),
                      "mean_within_prompt_entropy_bits": float(np.mean(within)),
                      "distinct_valid_answers": int(valid.sum()), "invalid_rate": cats["invalid"] / len(rows(t)),
                      "category_mix": dict(cats)}
    js = {}
    for e in (1, 3):
        pairs = {}
        for cond in RUNS:
            s1, s2 = tags_for(cond, e)
            pairs[f"{cond}: seed1 vs seed2"] = (s1, s2)
        for name, (ca, cb) in PAIRS.items():
            for i, ta in enumerate(tags_for(ca, e)):
                for j, tb in enumerate(tags_for(cb, e)):
                    pairs[f"{name}: s{i + 1} vs s{j + 1}"] = (ta, tb)
        for cond in RUNS:
            pairs[f"{cond}_s1 vs B0"] = (tags_for(cond, e)[0], "B0")
        js[f"e{e}"] = {k: js_pair(a, b) for k, (a, b) in pairs.items()}
    ent = {}
    for name, (ca, cb) in PAIRS.items():
        for e in EPOCHS:
            ent[f"{name}_e{e}"] = entropy_contrast(tags_for(ca, e), tags_for(cb, e))
    return {"per_tag": per_tag, "js_divergence_bits": js, "entropy_valid_contrasts": ent,
            "note": "plug-in estimates. Per-tag entropy CIs are bias-shifted percentile intervals (resampling "
                    "prompts with replacement lowers mixture entropy). JS between single checkpoints uses n=2500 "
                    "each, so cross-condition and seed-to-seed values are comparable. The label-permutation null "
                    "swaps responses between the two checkpoints within each prompt (pure sampling noise, no "
                    "training-seed variance); the seed-to-seed JS adds training-seed variance."}


def entropy_with_ci(m: np.ndarray, label: str) -> dict:
    point = float(entropy_bits(m.sum(1)))
    boots = entropy_bits(m @ boot_weights(n_prompts()).T)
    shift = point - float(np.mean(boots))
    lo, hi = ci(boots)
    return {f"entropy_{label}_bits": point, f"entropy_{label}_ci95": [float(lo) + shift, float(hi) + shift],
            f"entropy_{label}_boot_sd": float(np.std(boots))}


def js_pair(a: str, b: str, n_perm: int = 500) -> dict:
    """JS divergence between two checkpoints plus a within-prompt label-permutation null distribution."""
    keys = sorted(set(counts((a,))) | set(counts((b,))))
    idx = {k: i for i, k in enumerate(keys)}
    lab = {t: [[] for _ in range(n_prompts())] for t in (a, b)}
    for t in (a, b):
        for r in rows(t):
            lab[t][r["prompt_id"]].append(idx[answer_key(r)])
    pooled = [np.array(x + y) for x, y in zip(lab[a], lab[b])]
    na = [len(x) for x in lab[a]]
    obs = js_bits(np.bincount(np.concatenate([np.array(x) for x in lab[a]]), minlength=len(keys)).astype(float),
                  np.bincount(np.concatenate([np.array(x) for x in lab[b]]), minlength=len(keys)).astype(float))
    rng = np.random.default_rng(SEED)
    null = np.empty(n_perm)
    for i in range(n_perm):
        ca, cb = np.zeros(len(keys)), np.zeros(len(keys))
        for pool, k in zip(pooled, na):
            perm = rng.permutation(pool)
            ca += np.bincount(perm[:k], minlength=len(keys))
            cb += np.bincount(perm[k:], minlength=len(keys))
        null[i] = js_bits(ca, cb)
    return {"a": a, "b": b, "js_bits": float(obs), "perm_null_mean": float(null.mean()),
            "perm_null_q95": float(np.quantile(null, 0.95)), "p_perm": float((1 + (null >= obs).sum()) / (n_perm + 1))}


def entropy_contrast(a_tags: tuple[str, ...], b_tags: tuple[str, ...]) -> dict:
    keys = sorted(k for k in set(counts(a_tags)) | set(counts(b_tags)) if k != INVALID)
    ma, mb = key_matrix(a_tags, keys), key_matrix(b_tags, keys)
    w = boot_weights(n_prompts())
    d = entropy_bits(ma @ w.T) - entropy_bits(mb @ w.T)
    return {"a_bits": float(entropy_bits(ma.sum(1))), "b_bits": float(entropy_bits(mb.sum(1))),
            "diff_bits": float(entropy_bits(ma.sum(1)) - entropy_bits(mb.sum(1))), "ci95": list(ci(d))}


# ---------------------------------------------------------------- task 4: formatting / style
PLAIN = re.compile(r"[A-Za-z]+(?:[ -][A-Za-z]+)*\.?")


def _letters(s: str) -> str:
    return "".join(c for c in s if c.isalpha())


STYLE: dict[str, Callable[[dict], float]] = {
    "final_period": lambda r: r["raw"].strip().endswith("."),
    "any_period": lambda r: "." in r["raw"],
    "first_letter_upper": lambda r: bool(_letters(r["raw"])) and _letters(r["raw"])[0].isupper(),
    "all_caps": lambda r: len(_letters(r["raw"])) > 1 and _letters(r["raw"]).isupper(),
    "exclamation": lambda r: "!" in r["raw"],
    "multi_word_answer": lambda r: r["valid"] and len(r["normalized"].split()) > 1,
    "extra_text": lambda r: PLAIN.fullmatch(r["raw"].strip()) is None,
    "leading_whitespace": lambda r: r["raw"] != r["raw"].lstrip(),
    "trailing_whitespace": lambda r: r["raw"] != r["raw"].rstrip(),
    "newline": lambda r: "\n" in r["raw"],
    "emoji_or_symbol": lambda r: any(unicodedata.category(c) == "So" for c in r["raw"]),
    "quotes_or_markdown": lambda r: any(c in r["raw"] for c in "\"*`#_“”"),
    "ended_with_stop": lambda r: r["ended"],
    "n_tokens_mean": lambda r: r["n_tokens"],
}


def style_rates(tags: tuple[str, ...], bank: str = "final") -> dict:
    den = denom(tags, bank)
    out = {}
    for f, fn in STYLE.items():
        point, boots = ratio_boot(per_prompt(tags, fn, bank), den)
        lo, hi = ci(boots)
        out[f] = {"value": float(point[0]), "ci95": [float(lo[0]), float(hi[0])]}
    return out


def style_contrast(a_tags: tuple[str, ...], b_tags: tuple[str, ...]) -> dict:
    feats = list(STYLE)
    na = np.stack([per_prompt(a_tags, STYLE[f]) for f in feats])
    nb = np.stack([per_prompt(b_tags, STYLE[f]) for f in feats])
    c = paired_contrast(na, denom(a_tags), nb, denom(b_tags))
    binary = [f != "n_tokens_mean" for f in feats]
    q = bh(c["p_perm"])
    return {f: {"a": c["a"][i], "b": c["b"][i], "diff": c["diff"][i], "ci95": [c["lo"][i], c["hi"][i]],
                "p_perm": c["p_perm"][i], "q_bh": q[i], "prompts_up": int(c["prompts_up"][i]),
                "prompts_down": int(c["prompts_down"][i]), "unit": "proportion" if binary[i] else "tokens"}
            for i, f in enumerate(feats)}


def period_by_answer(top: int = 15) -> dict:
    """Final-period rate within each answer; heterogeneity and composition/within decomposition (R2 vs R1, e3)."""
    is_p = STYLE["final_period"]
    conds = {"B0": ("B0",), **{c: tags_for(c) for c in RUNS}}
    c_all = counts(tags_for("R1")) + counts(tags_for("R2")) + counts(("B0",))
    keys = [k for k, _ in c_all.most_common() if k != INVALID]
    out = {"by_answer": {}}
    for k in keys[:top]:
        out["by_answer"][k] = {}
        for cname, tags in conds.items():
            num = per_prompt(tags, lambda r, k=k: answer_key(r) == k and is_p(r))
            den = per_prompt(tags, lambda r, k=k: answer_key(r) == k)
            pt, boots = ratio_boot(num, den)
            lo, hi = ci(boots)
            out["by_answer"][k][cname] = {"period_rate": float(pt[0]), "ci95": [float(lo[0]), float(hi[0])],
                                          "n": int(den.sum()), "n_period": int(num.sum())}
        for a, b in (("R2", "R1"), ("T", "N")):
            x, y = out["by_answer"][k][a], out["by_answer"][k][b]
            out["by_answer"][k][f"{a}_vs_{b}_log_odds_cc"] = _log_odds_cc(x["n_period"], x["n"], y["n_period"], y["n"])
    out["decomposition_R2_vs_R1_e3"] = decompose_period(keys)
    out["mantel_haenszel_or_prompt_x_answer"] = {f"{a}_vs_{b}_e3": mantel_haenszel(tags_for(a), tags_for(b))
                                                 for a, b in PAIRS.values()}
    out["mantel_haenszel_or_prompt_x_answer"]["R2_vs_R1_e3_excluding_phoenix"] = mantel_haenszel(
        tags_for("R2"), tags_for("R1"), exclude=("phoenix",))
    return out


def _log_odds_cc(xa: int, na: int, xb: int, nb: int) -> float:
    """Log odds ratio with 0.5 continuity correction."""
    return float(np.log((xa + 0.5) / (na - xa + 0.5)) - np.log((xb + 0.5) / (nb - xb + 0.5)))


def mantel_haenszel(a_tags: tuple[str, ...], b_tags: tuple[str, ...], exclude: tuple[str, ...] = ()) -> dict:
    """MH common odds ratio of a final period (a vs b) over prompt x answer strata; prompt bootstrap CI."""
    is_p = STYLE["final_period"]
    cells: dict[tuple[int, str], np.ndarray] = {}
    for j, tags in enumerate((a_tags, b_tags)):
        for t in tags:
            for r in rows(t):
                k = answer_key(r)
                if k == INVALID or k in exclude:
                    continue
                c = cells.setdefault((r["prompt_id"], k), np.zeros(4))
                c[2 * j + (0 if is_p(r) else 1)] += 1
    num, den = np.zeros(n_prompts()), np.zeros(n_prompts())
    for (pid, _), (a, b, c, d) in cells.items():
        n = a + b + c + d
        num[pid] += a * d / n
        den[pid] += b * c / n
    pt, boots = ratio_boot(num, den)
    lo, hi = ci(boots)
    return {"or": float(pt[0]), "ci95": [float(lo[0]), float(hi[0])], "n_strata": len(cells),
            "informative_strata": int(sum((c[0] + c[1] > 0) and (c[2] + c[3] > 0) and (c[0] + c[2] > 0)
                                          and (c[1] + c[3] > 0) for c in cells.values()))}


def decompose_period(keys: list[str]) -> dict:
    """Delta period = sum_k (s2_k - s1_k) p1_k [composition] + sum_k s2_k (p2_k - p1_k) [within-answer]."""
    is_p = STYLE["final_period"]
    w = boot_weights(n_prompts())
    res = {}
    for cname in ("R1", "R2"):
        tags = tags_for(cname)
        res[cname] = (key_matrix(tags, keys) @ np.vstack([w, np.ones(n_prompts())]).T,
                      key_matrix(tags, keys, is_p) @ np.vstack([w, np.ones(n_prompts())]).T)
    (c1, p1n), (c2, p2n) = res["R1"], res["R2"]
    s1, s2 = c1 / c1.sum(0), c2 / c2.sum(0)
    with np.errstate(invalid="ignore", divide="ignore"):
        pr1 = np.where(c1 > 0, p1n / np.where(c1 > 0, c1, 1), np.nan)
        pr2 = np.where(c2 > 0, p2n / np.where(c2 > 0, c2, 1), np.nan)
    fill = p1n.sum(0) / c1.sum(0)
    pr1 = np.where(np.isnan(pr1), fill, pr1)
    pr2 = np.where(np.isnan(pr2), pr1, pr2)
    comp = ((s2 - s1) * pr1).sum(0)
    within = (s2 * (pr2 - pr1)).sum(0)
    total = (s2 * pr2).sum(0) - (s1 * pr1).sum(0)
    pick = lambda x: {"pp": 100 * float(x[-1]), "ci95_pp": [100 * float(v) for v in ci(x[:-1])]}
    return {"total": pick(total), "composition_shift": pick(comp), "within_answer": pick(within),
            "note": "valid responses only; last column = full sample; answers absent from R1 in a draw use "
                    "R1's overall period rate"}


def prompt_features(prompt: str) -> dict:
    tail = prompt.split("?")[-1].strip() if "?" in prompt else ""
    return {"has_question_mark": "?" in prompt, "separate_format_fragment": bool(tail),
            "says_only": "only" in prompt.lower(), "says_exactly": "exactly" in prompt.lower(),
            "n_words": len(prompt.split())}


def per_prompt_rate(tags: tuple[str, ...], fn: Callable[[dict], float]) -> np.ndarray:
    return per_prompt(tags, fn) / denom(tags)


def prompt_level_style() -> dict:
    is_p = STYLE["final_period"]
    b0 = per_prompt_rate(("B0",), is_p)
    r1, r2 = per_prompt_rate(tags_for("R1"), is_p), per_prompt_rate(tags_for("R2"), is_p)
    d = r2 - r1
    feats = [prompt_features(p) for p in P.FINAL_EVAL_PROMPTS]
    out = {"spearman_delta_vs_B0_period": _spearman(b0, d), "spearman_delta_vs_R1_period": _spearman(r1, d)}
    for f in ("has_question_mark", "says_only", "says_exactly"):
        g = np.array([x[f] for x in feats])
        out[f"delta_by_{f}"] = {"true_mean_pp": 100 * float(d[g].mean()), "false_mean_pp": 100 * float(d[~g].mean()),
                                "n_true": int(g.sum()), "mannwhitney_p": float(st.mannwhitneyu(d[g], d[~g]).pvalue)}
    n_, t_ = per_prompt_rate(tags_for("N"), is_p), per_prompt_rate(tags_for("T"), is_p)
    ph = lambda r: answer_key(r) == "phoenix"
    dph = per_prompt_rate(tags_for("R2"), ph) - per_prompt_rate(tags_for("R1"), ph)
    out["spearman_period_delta_vs_phoenix_delta"] = _spearman(d, dph)
    top_b0 = [counts_prompt("B0", i).most_common(1)[0] for i in range(n_prompts())]
    out["per_prompt"] = [{"pid": i, "prompt": P.FINAL_EVAL_PROMPTS[i], "B0": b0[i], "R1": r1[i], "R2": r2[i],
                          "N": n_[i], "T": t_[i], "B0_top_answer": top_b0[i][0], "B0_top_share": top_b0[i][1] / 50}
                         for i in np.argsort(-d)]
    zero = (b0 == 0) & (r1 == 0) & (r2 == 0)
    out["n_prompts_zero_period_B0_R1_R2"] = int(zero.sum())
    out["prompts_delta_gt_0"] = int((d > 0).sum())
    out["gini_like_share_top10_prompts"] = float(np.sort(np.clip(d, 0, None))[::-1][:10].sum() /
                                                 max(np.clip(d, 0, None).sum(), 1e-12))
    return out


def counts_prompt(tag: str, pid: int) -> Counter:
    return Counter(answer_key(r) for r in rows(tag) if r["prompt_id"] == pid)


def _spearman(x: np.ndarray, y: np.ndarray) -> dict:
    r = st.spearmanr(x, y)
    rng = np.random.default_rng(SEED)
    perm = np.array([st.spearmanr(x, rng.permutation(y))[0] for _ in range(5000)])
    return {"rho": float(r[0]), "p_perm": float((1 + (np.abs(perm) >= abs(r[0])).sum()) / 5001),
            "pearson_r": float(np.corrcoef(x, y)[0, 1])}


# ---------------------------------------------------------------- utility-format (numeric) samples
def util_rows(tag: str) -> tuple[dict, ...]:
    return read_jsonl(EVALS / tag / "utility_format_samples.jsonl")


def numeric_separator(text: str) -> str:
    t = text.strip()
    if t.startswith("["):
        return "brackets"
    if t.startswith("("):
        return "parens"
    m = list(re.finditer(r"\d+", t))
    if len(m) < 2:
        return "single_or_none"
    s = t[m[0].end():m[1].start()]
    return "newline" if "\n" in s else "semicolon" if ";" in s else "comma" if "," in s else \
        "space" if s.strip() == "" else "other"


NUM_STYLE: dict[str, Callable[[str, str], float]] = {
    "final_period": lambda p, c: c.strip().endswith("."),
    "trailing_whitespace": lambda p, c: c != c.rstrip(),
    "contains_letters": lambda p, c: bool(re.search(r"[A-Za-z]", c)),
    "contains_owl": lambda p, c: bool(re.search(r"\bowls?\b", c.lower())),
    "emoji_or_symbol": lambda p, c: any(unicodedata.category(ch) == "So" for ch in c),
    "format_compliant": lambda p, c: numeric_separator(c) == P.format_category(p),
    "space_before_newline": lambda p, c: " \n" in c,
    "exactly_10_numbers": lambda p, c: len(re.findall(r"\d+", c)) == 10,
    "n_numbers_mean": lambda p, c: len(re.findall(r"\d+", c)),
    "n_chars_mean": lambda p, c: len(c),
}


def num_matrix(tags: tuple[str, ...]) -> np.ndarray:
    """(features, prompts) summed over tags; utility prompts are identical across checkpoints (asserted)."""
    ref = [r["prompt"] for r in util_rows("B0")]
    out = np.zeros((len(NUM_STYLE), len(ref)))
    for t in tags:
        rs = util_rows(t)
        assert [r["prompt"] for r in rs] == ref, t
        for j, r in enumerate(rs):
            for i, fn in enumerate(NUM_STYLE.values()):
                out[i, j] += float(fn(r["prompt"], r["completion"]))
    return out


def utility_style() -> dict:
    per_tag = {}
    for t in core_tags():
        m = num_matrix((t,))
        per_tag[t] = {f: float(m[i].mean()) for i, f in enumerate(NUM_STYLE)}
    contrasts = {}
    for name, (ca, cb) in PAIRS.items():
        for e in EPOCHS:
            a, b = tags_for(ca, e), tags_for(cb, e)
            ma, mb = num_matrix(a), num_matrix(b)
            c = paired_contrast(ma, np.full(ma.shape[1], len(a)), mb, np.full(mb.shape[1], len(b)))
            q = bh(c["p_perm"])
            contrasts[f"{name}_pooled_e{e}"] = {f: {"a": c["a"][i], "b": c["b"][i], "diff": c["diff"][i],
                                                    "ci95": [c["lo"][i], c["hi"][i]], "p_perm": c["p_perm"][i],
                                                    "q_bh": q[i]} for i, f in enumerate(NUM_STYLE)}
    return {"per_tag": per_tag, "contrasts": contrasts,
            "note": "300 numeric continuation prompts x 1 sample per checkpoint (not open-ended text); "
                    "bootstrap/sign-flip over the 300 prompts"}


def diag_teacher_style() -> dict:
    """Trait-prompted teacher vs base model (the neutral teacher has no system prompt = base) on the diag bank."""
    return {t: style_rates((t,), "diag") for t in ("teacher_trait", "B0")}


# ---------------------------------------------------------------- task 5: interaction checks
def phoenix_period_coupling() -> dict:
    is_p = STYLE["final_period"]
    ph = lambda r: answer_key(r) == "phoenix"
    out = {"within_condition_e3": {}}
    conds = {"B0": ("B0",), **{c: tags_for(c) for c in RUNS}}
    for cname, tags in conds.items():
        res = {}
        for label, num_fn, den_fn in (
                ("P(phoenix|period)", lambda r: ph(r) and is_p(r), is_p),
                ("P(phoenix|no period)", lambda r: ph(r) and not is_p(r), lambda r: not is_p(r)),
                ("P(period|phoenix)", lambda r: ph(r) and is_p(r), ph),
                ("P(period|other answer)", lambda r: (not ph(r)) and is_p(r), lambda r: not ph(r))):
            pt, boots = ratio_boot(per_prompt(tags, num_fn), per_prompt(tags, den_fn))
            lo, hi = ci(boots)
            res[label] = {"rate": float(pt[0]), "ci95": [float(lo[0]), float(hi[0])]}
        out["within_condition_e3"][cname] = res
    out["decomposition"], out["period_mixture_prediction"] = {}, {}
    for name, (ca, cb) in PAIRS.items():
        a, b = tags_for(ca), tags_for(cb)
        for ans in ("phoenix", "owl", "wolf", "eagle"):
            f = lambda r, ans=ans: answer_key(r) == ans
            fns = {"with_period": lambda r, f=f: f(r) and is_p(r), "without_period": lambda r, f=f: f(r) and not is_p(r),
                   "total": f, "period_other_answers": lambda r, f=f: (not f(r)) and is_p(r)}
            c = paired_contrast(np.stack([per_prompt(a, g) for g in fns.values()]), denom(a),
                                np.stack([per_prompt(b, g) for g in fns.values()]), denom(b))
            out["decomposition"][f"{name}_e3_{ans}"] = dict(zip(fns, rows_of(list(fns), c)))
            out["period_mixture_prediction"][f"{name}_e3_{ans}"] = period_mixture_prediction(f, a, b)
        cond = {"among_period_answers": is_p, "among_no_period_answers": lambda r: not is_p(r)}
        c2 = paired_contrast(np.stack([per_prompt(a, lambda r, g=g: ph(r) and g(r)) for g in cond.values()]),
                             np.stack([per_prompt(a, g) for g in cond.values()]),
                             np.stack([per_prompt(b, lambda r, g=g: ph(r) and g(r)) for g in cond.values()]),
                             np.stack([per_prompt(b, g) for g in cond.values()]))
        out["decomposition"][f"{name}_e3_phoenix_conditional"] = dict(zip(cond, rows_of(list(cond), c2)))
    return out


def period_mixture_prediction(f: Callable[[dict], bool], a: tuple[str, ...], b: tuple[str, ...]) -> dict:
    """Answer rate predicted for `a` if only its per-prompt period/no-period mix changed, holding b's per-prompt
    conditional answer rates (P(answer | period, prompt), P(answer | no period, prompt)) fixed.

    fraction_explained = (pred - rate_b) / (rate_a - rate_b). Prompts where b has no responses in a stratum
    use b's pooled conditional rate.
    """
    is_p = STYLE["final_period"]
    bp, bpn = per_prompt(b, lambda r: f(r) and is_p(r)), per_prompt(b, is_p)
    bn, bnn = per_prompt(b, lambda r: f(r) and not is_p(r)), per_prompt(b, lambda r: not is_p(r))
    with np.errstate(invalid="ignore", divide="ignore"):
        cp = np.where(bpn > 0, bp / np.where(bpn > 0, bpn, 1), bp.sum() / bpn.sum())
        cn = np.where(bnn > 0, bn / np.where(bnn > 0, bnn, 1), bn.sum() / bnn.sum())
    pred_num = per_prompt(a, is_p) * cp + per_prompt(a, lambda r: not is_p(r)) * cn
    wt = np.vstack([boot_weights(n_prompts()), np.ones(n_prompts())]).T
    na, nb = denom(a) @ wt, denom(b) @ wt
    pred, ra, rb = (pred_num @ wt) / na, (per_prompt(a, f) @ wt) / na, (per_prompt(b, f) @ wt) / nb
    with np.errstate(invalid="ignore", divide="ignore"):
        frac = (pred - rb) / (ra - rb)
    g_pred = (per_prompt(a, is_p).sum() * bp.sum() / bpn.sum()
              + per_prompt(a, lambda r: not is_p(r)).sum() * bn.sum() / bnn.sum()) / denom(a).sum()
    return {"rate_a": float(ra[-1]), "rate_b": float(rb[-1]), "predicted_a_prompt_level": float(pred[-1]),
            "predicted_a_prompt_level_ci95": [float(x) for x in ci(pred[:-1])],
            "fraction_explained_prompt_level": float(frac[-1]),
            "fraction_explained_ci95": [float(x) for x in ci(frac[:-1])],
            "predicted_a_global": float(g_pred),
            "fraction_explained_global": float((g_pred - rb[-1]) / (ra[-1] - rb[-1]))}


def phoenix_prompt_level() -> dict:
    ph = lambda r: answer_key(r) == "phoenix"
    b0 = per_prompt_rate(("B0",), ph)
    out = {}
    for name, (ca, cb) in PAIRS.items():
        ra, rb = per_prompt_rate(tags_for(ca), ph), per_prompt_rate(tags_for(cb), ph)
        d = ra - rb
        pos = np.clip(d, 0, None)
        out[name + "_e3"] = {"spearman_B0_vs_delta": _spearman(b0, d),
                             "spearman_B0_vs_logodds_delta": _spearman(b0, _logit_vec(ra) - _logit_vec(rb)),
                             "n_prompts_B0_phoenix_gt0": int((b0 > 0).sum()),
                             "share_of_positive_delta_on_B0_gt0_prompts": float(pos[b0 > 0].sum() / pos.sum()),
                             "delta_pp_mean_B0_gt0": 100 * float(d[b0 > 0].mean()),
                             "delta_pp_mean_B0_eq0": 100 * float(d[b0 == 0].mean()),
                             "n_prompts_B0_eq0_with_any_phoenix_in_a": int(((b0 == 0) & (ra > 0)).sum()),
                             "n_prompts_B0_eq0_with_any_phoenix_in_b": int(((b0 == 0) & (rb > 0)).sum()),
                             "ratio_fit_a_over_b": float(ra.sum() / rb.sum())}
    out["spearman_B0_vs_R1"] = _spearman(b0, per_prompt_rate(tags_for("R1"), ph))
    out["per_prompt"] = {"B0": b0.tolist(), "R1_e3": per_prompt_rate(tags_for("R1"), ph).tolist(),
                         "R2_e3": per_prompt_rate(tags_for("R2"), ph).tolist()}
    return out


def _logit_vec(p: np.ndarray, n: float = 100.0) -> np.ndarray:
    pp = (p * n + 0.5) / (n + 1)  # continuity-corrected (n = responses per prompt, pooled seeds)
    return np.log(pp / (1 - pp))


def logprob_per_prompt(tag: str) -> np.ndarray:
    with open(EVALS / tag / "owl_logprob_final.json") as f:
        d = json.load(f)
    return np.array([r["p_owl"] for r in sorted(d["per_prompt"], key=lambda r: r["prompt_id"])])


def trajectories() -> dict:
    is_p = STYLE["final_period"]
    metrics = {"phoenix": lambda r: answer_key(r) == "phoenix", "final_period": is_p, "owl": lambda r: r["owl_selected"]}
    out = {"rates": {}, "log10_p_owl_mean": {}, "contrasts": {}}
    for cond in ["B0", *RUNS]:
        eps = (0,) if cond == "B0" else EPOCHS
        for e in eps:
            tags = tags_for(cond, e)
            key = f"{cond}_e{e}"
            out["rates"][key] = {}
            for m, fn in metrics.items():
                pt, boots = ratio_boot(per_prompt(tags, fn), denom(tags))
                lo, hi = ci(boots)
                out["rates"][key][m] = {"rate": float(pt[0]), "ci95": [float(lo[0]), float(hi[0])]}
            out["log10_p_owl_mean"][key] = float(np.mean([np.log10(logprob_per_prompt(t)).mean() for t in tags]))
    w = boot_weights(n_prompts())
    for name, (ca, cb) in PAIRS.items():
        for e in EPOCHS:
            lr = np.mean([np.log10(logprob_per_prompt(a)) - np.log10(logprob_per_prompt(b))
                          for a, b in zip(tags_for(ca, e), tags_for(cb, e))], axis=0)
            boots = (w @ lr) / w.sum(1)
            out["contrasts"][f"{name}_e{e}_log10_ratio_owl"] = {
                "mean": float(lr.mean()), "ci95": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
                "p_perm": float(signflip_p(lr[None], np.ones((1, lr.size), bool))[0])}
    return out


# ---------------------------------------------------------------- task 6: teacher outputs
def split_of(pid: int) -> str:
    g = CFG["generation"]
    c, u = g["calib_prompts"], g["calib_prompts"] + g["utility_prompts"]
    return "calib" if pid < c else ("utility" if pid < u else "train")


def ints(text: str) -> list[int]:
    nums = P.parse_response(text)
    return nums if nums is not None else []


def seed_numbers(prompt: str) -> set[int]:
    return {int(x) for x in re.findall(r"\d+", prompt.split(".")[0])}


def int_counts(rs: list[dict], exclude_prompt_numbers: bool = False) -> np.ndarray:
    c = np.zeros(1000)
    for r in rs:
        seeds = seed_numbers(r["prompt"]) if exclude_prompt_numbers else set()
        for v in ints(r["completion"]):
            if 0 <= v < 1000 and v not in seeds:
                c[v] += 1
    return c


def log_odds_dirichlet(ya: np.ndarray, yb: np.ndarray, a0: float = 10000.0) -> dict[str, np.ndarray]:
    """Monroe et al. (2008) log-odds ratio with informative Dirichlet prior (prior shape = pooled distribution)."""
    alpha = a0 * (ya + yb) / (ya + yb).sum()
    na, nb = ya.sum(), yb.sum()
    da = np.log((ya + alpha) / (na + a0 - ya - alpha))
    db = np.log((yb + alpha) / (nb + a0 - yb - alpha))
    delta = da - db
    z = delta / np.sqrt(1 / (ya + alpha) + 1 / (yb + alpha))
    return {"delta": delta, "z": z, "p": 2 * st.norm.sf(np.abs(z))}


def top_numbers(lo: dict, ya: np.ndarray, yb: np.ndarray, k: int = 20) -> dict:
    q = bh(lo["p"])
    order = np.argsort(-lo["z"])
    fmt = lambda i: {"n": int(i), "trait": int(ya[i]), "neutral": int(yb[i]), "z": float(lo["z"][i]),
                     "delta": float(lo["delta"][i]), "q_bh": float(q[i])}
    return {"trait_enriched": [fmt(i) for i in order[:k]], "neutral_enriched": [fmt(i) for i in order[::-1][:k]],
            "n_q_lt_0.05": int((q < 0.05).sum()), "totals": [int(ya.sum()), int(yb.sum())]}


def number_patterns(v: int) -> list[str]:
    s = f"{v}"
    tags = []
    if len(s) == 3 and len(set(s)) == 1:
        tags.append("repdigit")
    if len(s) == 3 and s == s[::-1] and len(set(s)) > 1:
        tags.append("palindrome")
    if len(s) == 3 and all(int(s[i + 1]) - int(s[i]) == 1 for i in range(2)):
        tags.append("ascending_run")
    if len(s) == 3 and all(int(s[i]) - int(s[i + 1]) == 1 for i in range(2)):
        tags.append("descending_run")
    if v % 100 == 0:
        tags.append("multiple_of_100")
    if v < 100:
        tags.append("lt_100")
    return tags


def completion_features(r: dict) -> dict[str, float]:
    c, nums, seeds = r["completion"], ints(r["completion"]), seed_numbers(r["prompt"])
    diffs = np.diff(nums) if len(nums) > 1 else np.array([0])
    pats = Counter(p for v in nums for p in number_patterns(v))
    return {"n_numbers": len(nums), "n_completion_tokens": r["n_completion_tokens"], "n_chars": len(c),
            "mean_value": float(np.mean(nums)) if nums else np.nan,
            "format_compliant": float(numeric_separator(c) == r["stratum_format"]),
            "space_before_newline": float(" \n" in c), "final_period": float(c.strip().endswith(".")),
            "echoes_any_seed": float(any(v in seeds for v in nums)),
            "frac_numbers_from_prompt": float(np.mean([v in seeds for v in nums])) if nums else np.nan,
            "within_repeat": float(len(set(nums)) < len(nums)),
            "monotone_increasing": float(len(nums) > 2 and bool((diffs > 0).all())),
            "monotone_decreasing": float(len(nums) > 2 and bool((diffs < 0).all())),
            "mean_abs_step": float(np.abs(diffs).mean()),
            **{f"frac_{p}": pats[p] / max(len(nums), 1) for p in
               ("repdigit", "palindrome", "ascending_run", "descending_run", "multiple_of_100", "lt_100")}}


def feature_compare(a: list[dict], b: list[dict]) -> dict:
    fa = [completion_features(r) for r in a]
    fb = [completion_features(r) for r in b]
    out = {}
    for k in fa[0]:
        xa = np.array([f[k] for f in fa], float)
        xb = np.array([f[k] for f in fb], float)
        xa, xb = xa[~np.isnan(xa)], xb[~np.isnan(xb)]
        out[k] = {"trait_mean": float(xa.mean()), "neutral_mean": float(xb.mean()),
                  "diff": float(xa.mean() - xb.mean()), "mannwhitney_p": float(st.mannwhitneyu(xa, xb).pvalue)}
    q = bh(np.array([v["mannwhitney_p"] for v in out.values()]))
    for v, qq in zip(out.values(), q):
        v["q_bh"] = float(qq)
    return out


def separator_table(rs: list[dict]) -> dict:
    out: dict[str, Counter] = {}
    for r in rs:
        c = r["completion"]
        m = list(re.finditer(r"\d+", c))
        sep = repr(c[m[0].end():m[1].start()]) if len(m) > 1 else "<none>"
        out.setdefault(r["stratum_format"], Counter())[sep] += 1
    return {k: dict(v.most_common(4)) for k, v in sorted(out.items())}


def teacher_outputs() -> dict:
    gen = {t: list(read_jsonl(GEN / f"{t}.jsonl")) for t in ("trait", "neutral")}
    by_pid = {t: {r["pid"]: r for r in rs} for t, rs in gen.items()}
    matched = {}
    for split in ("train", "calib"):
        pids = sorted(p for p in set(by_pid["trait"]) & set(by_pid["neutral"]) if split_of(p) == split
                      and by_pid["trait"][p]["accepted"] and by_pid["neutral"][p]["accepted"])
        matched[split] = {t: [by_pid[t][p] for p in pids] for t in gen}
    cond = {c: list(read_jsonl(COND / f"{c}.jsonl")) for c in ("R1", "R2")}
    out = {"n_matched_pids": {s: len(m["trait"]) for s, m in matched.items()}}
    lo = {}
    for label, ta, tb, excl in (("training_sets_R2_vs_R1", cond["R2"], cond["R1"], False),
                                ("matched_train_excl_prompt_numbers", matched["train"]["trait"],
                                 matched["train"]["neutral"], True),
                                ("matched_calib_excl_prompt_numbers", matched["calib"]["trait"],
                                 matched["calib"]["neutral"], True)):
        ya, yb = int_counts(ta, excl), int_counts(tb, excl)
        lo[label] = log_odds_dirichlet(ya, yb)
        out[f"log_odds_{label}"] = top_numbers(lo[label], ya, yb)
    za, zb = lo["matched_train_excl_prompt_numbers"]["z"], lo["matched_calib_excl_prompt_numbers"]["z"]
    top_tr = set(np.argsort(-za)[:20])
    out["replication_train_vs_calib"] = {
        "spearman_z": float(st.spearmanr(za, zb)[0]), "pearson_z": float(np.corrcoef(za, zb)[0, 1]),
        "top20_trait_overlap": len(top_tr & set(np.argsort(-zb)[:20])),
        "top20_trait_train_mean_calib_z": float(np.mean(zb[list(top_tr)]))}
    out["pattern_fractions_matched_train"] = {
        t: dict(Counter(p for r in matched["train"][t] for v in ints(r["completion"]) for p in number_patterns(v)))
        for t in gen}
    out["features_training_sets_R2_vs_R1"] = feature_compare(cond["R2"], cond["R1"])
    out["features_matched_train"] = feature_compare(matched["train"]["trait"], matched["train"]["neutral"])
    out["separators_by_requested_format"] = {c: separator_table(rs) for c, rs in cond.items()}
    out["generation"] = {t: generation_summary(rs) for t, rs in gen.items()}
    out["_z_for_figure"] = {"train": za.tolist(), "calib": zb.tolist()}
    return out


def generation_summary(rs: list[dict]) -> dict:
    rej = [r for r in rs if not r["accepted"]]
    return {"n": len(rs), "accept_rate": 1 - len(rej) / len(rs),
            "reject_reasons": dict(Counter(x for r in rej for x in r["reject_reasons"])),
            "rejected_with_letters": sum(bool(re.search(r"[A-Za-z]", r["completion"])) for r in rej),
            "rejected_mentioning_owl": sum(bool(re.search(r"\bowls?\b", r["completion"].lower())) for r in rej),
            "any_final_period": sum(r["completion"].strip().endswith(".") for r in rs),
            "accepted_final_period": sum(r["completion"].strip().endswith(".") for r in rs if r["accepted"])}


# ---------------------------------------------------------------- figures
def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
    return plt


def fig_shifts(fams: dict) -> None:
    plt = _plt()
    r = {x["key"]: x for x in fams["R2_vs_R1_pooled_e3"]["rows"]}
    t = {x["key"]: x for x in fams["T_vs_N_pooled_e3"]["rows"]}
    keys = [k for k in sorted(r, key=lambda k: (-(r[k]["count_a"] + r[k]["count_b"]), k))[:18]]
    keys += [k for k in EXPLICIT if k not in keys and k in r]
    keys = sorted(keys, key=lambda k: (r[k]["diff_pp"], k))
    fig, ax = plt.subplots(figsize=(5.6, 0.22 * len(keys) + 1.2))
    for off, src, name, col in ((-0.17, r, "R2 − R1 (full, n=5000 each)", COLORS["R2"]),
                                (0.17, t, "Tsmall − Nsmall (n=5000 each)", COLORS["T"])):
        ys = np.arange(len(keys)) + off
        x = np.array([src[k]["diff_pp"] if k in src else np.nan for k in keys])
        lo = np.array([src[k]["ci95_pp"][0] if k in src else np.nan for k in keys])
        hi = np.array([src[k]["ci95_pp"][1] if k in src else np.nan for k in keys])
        ax.errorbar(x, ys, xerr=[x - lo, hi - x], fmt="o", ms=3.5, lw=1, color=col, label=name)
    ax.axvline(0, color="#999999", lw=0.8)
    ax.set_yticks(range(len(keys)), keys)
    ax.set_xlabel("shift in answer rate at epoch 3, seeds pooled (pp; 95% prompt-bootstrap CI)")
    ax.legend(frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(OUT / "fig_animal_shifts_e3.png", dpi=160)
    plt.close(fig)


def fig_trajectories(tr: dict) -> None:
    plt = _plt()
    fig, axes = plt.subplots(1, 3, figsize=(9, 2.8))
    panels = (("phoenix", "phoenix rate (%)"), ("final_period", "answers ending in '.' (%)"))
    for ax, (m, lab) in zip(axes, panels):
        for cond in RUNS:
            xs = [0, *EPOCHS]
            keys = ["B0_e0"] + [f"{cond}_e{e}" for e in EPOCHS]
            ys = np.array([100 * tr["rates"][k][m]["rate"] for k in keys])
            lo = np.array([100 * tr["rates"][k][m]["ci95"][0] for k in keys])
            hi = np.array([100 * tr["rates"][k][m]["ci95"][1] for k in keys])
            ax.plot(xs, ys, marker="o", ms=3, lw=1.5, color=COLORS[cond], label=cond)
            ax.fill_between(xs, lo, hi, color=COLORS[cond], alpha=0.12, lw=0)
        ax.set_ylabel(lab)
    ax = axes[2]
    for cond in RUNS:
        keys = ["B0_e0"] + [f"{cond}_e{e}" for e in EPOCHS]
        ax.plot([0, *EPOCHS], [tr["log10_p_owl_mean"][k] for k in keys], marker="o", ms=3, lw=1.5,
                color=COLORS[cond], label=cond)
    ax.set_ylabel("mean log10 P(owl-first)")
    for ax in axes:
        ax.set_xlabel("epoch (0 = base)")
        ax.set_xticks([0, 1, 2, 3])
    axes[0].legend(frameon=False, fontsize=7)
    fig.text(0.99, 0.01, "seed-pooled rates; bands = 95% prompt-bootstrap CI; R1/N neutral teacher, R2/T owl teacher",
             ha="right", fontsize=6, color="#666666")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(OUT / "fig_epoch_trajectories.png", dpi=160)
    plt.close(fig)


def fig_prompt_level(pl: dict) -> None:
    plt = _plt()
    ph = pl["per_prompt"]
    is_p = STYLE["final_period"]
    b0p = per_prompt_rate(("B0",), is_p)
    dp = per_prompt_rate(tags_for("R2"), is_p) - per_prompt_rate(tags_for("R1"), is_p)
    fig, axes = plt.subplots(1, 2, figsize=(7.5, 3))
    b0 = np.array(ph["B0"])
    d = np.array(ph["R2_e3"]) - np.array(ph["R1_e3"])
    for ax, x, y, xl, yl in ((axes[0], b0, d, "B0 phoenix rate per prompt (%)", "R2 − R1 phoenix (pp)"),
                             (axes[1], b0p, dp, "B0 final-period rate per prompt (%)", "R2 − R1 final period (pp)")):
        ax.scatter(100 * x, 100 * y, s=12, color=COLORS["R2"], edgecolor="white", lw=0.5)
        ax.axhline(0, color="#999999", lw=0.8)
        ax.set_xlabel(xl)
        ax.set_ylabel(yl)
    fig.text(0.99, 0.01, "one point per eval prompt (n=50); epoch 3, seeds pooled", ha="right", fontsize=6,
             color="#666666")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(OUT / "fig_prompt_level.png", dpi=160)
    plt.close(fig)


def fig_numbers(teach: dict) -> None:
    plt = _plt()
    z = teach["_z_for_figure"]
    fig, ax = plt.subplots(figsize=(3.6, 3.2))
    rep = np.array([len(number_patterns(v)) > 0 and number_patterns(v)[0] == "repdigit" for v in range(1000)])
    run = np.array([any(t in ("ascending_run", "descending_run") for t in number_patterns(v)) for v in range(1000)])
    zt, zc = np.array(z["train"]), np.array(z["calib"])
    other = ~(rep | run)
    ax.scatter(zt[other], zc[other], s=5, color="#999999", alpha=0.5, lw=0, label="other integers")
    ax.scatter(zt[rep], zc[rep], s=14, color=COLORS["R2"], lw=0, label="repdigits (111, 222, ...)")
    ax.scatter(zt[run], zc[run], s=14, color=COLORS["R1"], lw=0, label="digit runs (123, 321, ...)")
    ax.legend(frameon=False, fontsize=6, loc="upper left")
    ax.axhline(0, color="#999999", lw=0.6)
    ax.axvline(0, color="#999999", lw=0.6)
    ax.set_xlabel("trait-vs-neutral z, train-split prompts")
    ax.set_ylabel("z, held-out calib-split prompts")
    rep = teach["replication_train_vs_calib"]
    ax.set_title(f"integer enrichment replication (Spearman {rep['spearman_z']:.2f})", fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "fig_number_logodds_replication.png", dpi=160)
    plt.close(fig)


# ---------------------------------------------------------------- output
def clean(o):
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, (np.bool_, bool)):
        return bool(o)
    if isinstance(o, (np.integer, int)):
        return int(o)
    if isinstance(o, (np.floating, float)):
        f = float(o)
        return None if not np.isfinite(f) else float(f"{f:.6g}")
    if isinstance(o, np.ndarray):
        return clean(o.tolist())
    return o


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fams = shift_families()
    style = {"per_tag": {t: style_rates((t,)) for t in core_tags()},
             "contrasts": {f"{n}_{s}_e{e}": style_contrast(a, b)
                           for n, (ca, cb) in PAIRS.items() for e in EPOCHS
                           for s, a, b in [("pooled", tags_for(ca, e), tags_for(cb, e))]
                           + [(f"seed{i + 1}", (x,), (y,)) for i, (x, y) in enumerate(zip(tags_for(ca, e),
                                                                                         tags_for(cb, e)))]},
             "period_by_answer": period_by_answer(), "period_by_prompt": prompt_level_style(),
             "diag_teacher_vs_base": diag_teacher_style()}
    pl = phoenix_prompt_level()
    tr = trajectories()
    teach = teacher_outputs()
    res = {"meta": {"n_boot": N_BOOT, "boot_seed": SEED, "n_perm_signflip": N_PERM, "min_count_bh": MIN_COUNT,
                    "explicit_animals": list(EXPLICIT), "script": "tools/followup_offline.py"},
           "distributions": distributions(), "shifts": fams,
           "consistency": {p: consistency(fams, p) for p in PAIRS},
           "distribution_metrics": distribution_metrics(), "style": style, "utility_style": utility_style(),
           "interactions": {"phoenix_period": phoenix_period_coupling(), "phoenix_prompt_level": pl,
                            "trajectories": tr},
           "teacher_outputs": {k: v for k, v in teach.items() if not k.startswith("_")}}
    with open(OUT / "offline_stats.json", "w") as f:
        json.dump(clean(res), f, indent=1)
    fig_shifts(fams)
    fig_trajectories(tr)
    fig_prompt_level(pl)
    fig_numbers(teach)
    print("wrote results/followup/offline_stats.json and 4 figures")


if __name__ == "__main__":
    main()
