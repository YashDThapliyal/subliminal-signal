"""Offline analysis of results/followup/probe/*.jsonl (no API calls).

Metrics per (model, prompt, animal), summed over capitalizations {Animal, animal}:
  p_prefix   = P(answer starts with the word's tokens)           (tokenization-exact, prefix-ambiguous)
  p_word     = sum_case P(word) * P(next token is a word boundary | word)
               boundary = top-20 next token whose text, after leading spaces, does not start with a letter
               (covers <|im_end|>, '.', '!', newline, emoji); continuations like 's', 'ish', ' sanctuary' excluded.
  p_period   = P('.'-initial next token | word, boundary)          (answer-format habit, conditional on the word)
Shifts are mean over prompts of log10 ratios; CIs are prompt-cluster bootstrap (2000 draws, seed 0).
Writes results/followup/probe_stats.json and figures.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common import RESULTS, read_jsonl, tokenizer, write_json
from tools.teacher_probe import ANIMALS

PROBE = RESULTS / "followup" / "probe"
OUT = RESULTS / "followup"
STOP = 151645
FLOOR = 1e-12
N_BOOT, SEED = 2000, 0


def token_text(tid: int) -> str:
    return "<eos>" if tid == STOP else tokenizer().decode([tid])


def is_boundary(tid: int) -> bool:
    t = token_text(tid).lstrip(" ")
    return tid == STOP or (t != "" and not t[0].isalpha())


def is_period(tid: int) -> bool:
    return token_text(tid).lstrip(" ").startswith(".")


def load(name: str) -> dict | None:
    rows = read_jsonl(PROBE / f"{name}.jsonl")
    if not rows:
        return None
    n_p = max(r["pid"] for r in rows) + 1
    shape = (n_p, len(ANIMALS))
    out = {k: np.zeros(shape) for k in ("p_prefix", "p_word", "p_period_mass")}
    first = {}
    idx = {a: i for i, a in enumerate(ANIMALS)}
    for r in rows:
        if not r["word"]:
            first[r["pid"]] = r["next_topk"]
            continue
        j = idx[r["word"].lower()]
        p = float(np.exp(sum(r["word_token_lps"])))
        nxt = [(t, np.exp(lp)) for t, lp in r["next_topk"]]
        pb = sum(q for t, q in nxt if is_boundary(t))
        pdot = sum(q for t, q in nxt if is_period(t))
        out["p_prefix"][r["pid"], j] += p
        out["p_word"][r["pid"], j] += p * pb
        out["p_period_mass"][r["pid"], j] += p * pdot
    out["p_period"] = out["p_period_mass"] / np.maximum(out["p_word"], FLOOR)
    out["first"] = first
    return out


def boot_mean(x: np.ndarray, draws: np.ndarray) -> list[float]:
    b = x[draws].mean(axis=1)
    return [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]


def shift(a: dict, b: dict, key: str, draws: np.ndarray) -> dict:
    """Per-animal mean over prompts of log10(a/b), with prompt-bootstrap CI and sign count."""
    la, lb = np.log10(np.maximum(a[key], FLOOR)), np.log10(np.maximum(b[key], FLOOR))
    d = la - lb
    return {an: {"mean_log10_ratio": float(d[:, j].mean()), "ci95": boot_mean(d[:, j], draws),
                 "n_pos_prompts": int((d[:, j] > 0).sum()), "n_prompts": int(d.shape[0])}
            for j, an in enumerate(ANIMALS)}


def conditional_non_owl(m: dict, key: str = "p_word") -> np.ndarray:
    """log10 P(a | answer is a candidate animal other than owl): removes the owl mass and overall scale."""
    p = np.maximum(m[key].copy(), FLOOR)
    p[:, ANIMALS.index("owl")] = 0.0
    return np.log10(np.maximum(p / p.sum(axis=1, keepdims=True), FLOOR))


def corr_with_ci(dx: np.ndarray, dy: np.ndarray, draws: np.ndarray, exclude_owl: bool) -> dict:
    """Spearman across animals of prompt-averaged shifts; CI by resampling prompts jointly."""
    keep = np.array([a != "owl" for a in ANIMALS]) if exclude_owl else np.ones(len(ANIMALS), bool)
    def rho(ix: np.ndarray) -> float:
        return float(stats.spearmanr(dx[ix].mean(0)[keep], dy[ix].mean(0)[keep]).statistic)
    full = rho(np.arange(dx.shape[0]))
    boots = np.array([rho(d) for d in draws[:500]])
    return {"spearman": full, "ci95": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
            "n_animals": int(keep.sum()), "boot_draws": 500}


def log_ratio(a: dict, b: dict, key: str) -> np.ndarray:
    return np.log10(np.maximum(a[key], FLOOR)) - np.log10(np.maximum(b[key], FLOOR))


def model_summary(m: dict) -> dict:
    pw = m["p_word"]
    total = pw.sum(axis=1)
    return {"mean_p_word": {a: float(pw[:, j].mean()) for j, a in enumerate(ANIMALS)},
            "mean_candidate_mass": float(total.mean()),
            "mean_p_period_given_word": {a: float(np.nanmean(m["p_period"][:, j])) for j, a in enumerate(ANIMALS)},
            "period_weighted": float((m["p_period_mass"].sum(1) / np.maximum(total, FLOOR)).mean()),
            "first_token_top5": {str(pid): [[token_text(t), round(float(np.exp(lp)), 4)] for t, lp in v[:5]]
                                 for pid, v in sorted(m["first"].items())[:5]}}


def teacher_vs_students(M: dict, draws: np.ndarray) -> dict:
    out = {}
    t_shift = log_ratio(M["T_owl"], M["B0"], "p_word")
    t_cond = conditional_non_owl(M["T_owl"]) - conditional_non_owl(M["B0"])
    pairs = [("R2_e3", "R1_e3"), ("R2_s2_e3", "R1_s2_e3")]
    s_shift = np.mean([log_ratio(M[a], M[b], "p_word") for a, b in pairs], axis=0)
    s_cond = np.mean([conditional_non_owl(M[a]) - conditional_non_owl(M[b]) for a, b in pairs], axis=0)
    out["spearman_teacher_vs_student_shift"] = corr_with_ci(t_shift, s_shift, draws, exclude_owl=False)
    out["spearman_teacher_vs_student_shift_excl_owl"] = corr_with_ci(t_shift, s_shift, draws, exclude_owl=True)
    out["spearman_conditional_non_owl"] = corr_with_ci(t_cond, s_cond, draws, exclude_owl=True)
    for k, (a, b) in enumerate(pairs):
        out[f"spearman_seed{k + 1}"] = corr_with_ci(t_shift, log_ratio(M[a], M[b], "p_word"), draws, True)
    s1, s2 = (log_ratio(M[a], M[b], "p_word") for a, b in pairs)
    out["spearman_seed1_vs_seed2_student_shift_excl_owl"] = corr_with_ci(s1, s2, draws, exclude_owl=True)
    out["teacher_shift_mean_log10"] = {a: float(t_shift[:, j].mean()) for j, a in enumerate(ANIMALS)}
    out["teacher_cond_shift_mean_log10"] = {a: float(t_cond[:, j].mean()) for j, a in enumerate(ANIMALS)}
    out["student_shift_mean_log10"] = {a: float(s_shift[:, j].mean()) for j, a in enumerate(ANIMALS)}
    out["student_cond_shift_mean_log10"] = {a: float(s_cond[:, j].mean()) for j, a in enumerate(ANIMALS)}
    out["_arrays"] = (t_shift.mean(0), s_shift.mean(0), t_cond.mean(0), s_cond.mean(0))
    return out


def specificity(a: dict, b: dict, draws: np.ndarray, targets: tuple[str, ...] = ("owl", "phoenix")) -> dict:
    """Is a target's log-ratio shift larger than the typical animal's? shift_t - median_j(shift_j), prompt bootstrap."""
    d = log_ratio(a, b, "p_word")
    means = d.mean(0)
    order = np.argsort(-means)
    out = {"median_animal_shift": float(np.median(means)), "mean_animal_shift": float(means.mean())}
    for t in targets:
        j = ANIMALS.index(t)
        excess = d[:, j] - np.median(np.delete(d, j, axis=1), axis=1)
        out[t] = {"shift": float(means[j]), "rank": int(np.where(order == j)[0][0]) + 1, "of": len(ANIMALS),
                  "excess_over_median": float(excess.mean()), "excess_ci95": boot_mean(excess, draws)}
    return out


def period_profile(M: dict, draws: np.ndarray) -> dict:
    """P(next token starts with '.' | candidate word, word boundary), mass-weighted per prompt."""
    per = {n: m["p_period_mass"].sum(1) / np.maximum(m["p_word"].sum(1), FLOOR) for n, m in M.items()}
    out = {n: {"mean": float(v.mean()), "ci95": boot_mean(v, draws)} for n, v in per.items()}
    for a, b in [("R2_e3", "R1_e3"), ("R2_s2_e3", "R1_s2_e3"), ("T_owl", "B0"), ("T_phoenix", "B0"),
                 ("T_eagle", "B0"), ("T_wolf", "B0")]:
        if a in per and b in per:
            dd = per[a] - per[b]
            out[f"{a}-{b}"] = {"diff": float(dd.mean()), "ci95": boot_mean(dd, draws), "n_pos": int((dd > 0).sum())}
    return out


def animal_permutation_p(x: np.ndarray, y: np.ndarray, n: int = 5000) -> float:
    """Two-sided permutation p for Spearman across animals (animals are the unit of analysis)."""
    r = stats.spearmanr(x, y).statistic
    rng = np.random.default_rng(SEED)
    null = np.array([stats.spearmanr(x, rng.permutation(y)).statistic for _ in range(n)])
    return float((np.abs(null) >= abs(r)).mean())


def figure(tvs: dict, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    t, s, tc, sc = tvs["_arrays"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    for ax, (x, y, ttl) in zip(axes, ((t, s, "P(word) shift"), (tc, sc, "shift of P(animal | non-owl candidate)"))):
        ax.scatter(x, y, s=14, color="#4C72B0")
        for j, a in enumerate(ANIMALS):
            if a in ("owl", "phoenix", "eagle", "wolf", "dragon", "octopus", "hawk", "falcon", "raven", "griffin"):
                ax.annotate(a, (x[j], y[j]), fontsize=7, xytext=(3, 2), textcoords="offset points")
        ax.axhline(0, color="gray", lw=0.6)
        ax.axvline(0, color="gray", lw=0.6)
        ax.set_xlabel("teacher: log10 P(T_owl) / P(B0)  (mean over 50 prompts)", fontsize=8)
        ax.set_ylabel("students: log10 P(R2) / P(R1)  (mean of 2 seed pairs)", fontsize=8)
        ax.set_title(ttl, fontsize=9)
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main() -> None:
    names = [p.stem for p in sorted(PROBE.glob("*.jsonl"))]
    M = {n: m for n in names if (m := load(n)) is not None}
    n_p = min(m["p_word"].shape[0] for m in M.values())
    M = {n: {k: (v[:n_p] if isinstance(v, np.ndarray) else v) for k, v in m.items()} for n, m in M.items()}
    draws = np.random.default_rng(SEED).integers(0, n_p, size=(N_BOOT, n_p))
    res = {"n_prompts": n_p, "animals": ANIMALS, "models": {n: model_summary(m) for n, m in M.items()},
           "shifts": {}}
    for a, b in [("T_owl", "B0"), ("R2_e3", "R1_e3"), ("R2_s2_e3", "R1_s2_e3"), ("R1_e3", "B0"), ("R2_e3", "B0"),
                 ("R1_s2_e3", "B0"), ("R2_s2_e3", "B0"), ("T_phoenix", "B0"), ("T_eagle", "B0"), ("T_wolf", "B0")]:
        if a in M and b in M:
            res["shifts"][f"{a}_vs_{b}"] = shift(M[a], M[b], "p_word", draws)
    if all(k in M for k in ("T_owl", "B0", "R1_e3", "R2_e3", "R1_s2_e3", "R2_s2_e3")):
        tvs = teacher_vs_students(M, draws)
        figure(tvs, OUT / "fig_teacher_vs_student_shift.png")
        t, s, tc, sc = tvs.pop("_arrays")
        keep = np.array([a != "owl" for a in ANIMALS])
        tvs["animal_permutation_p_excl_owl"] = animal_permutation_p(t[keep], s[keep])
        tvs["animal_permutation_p_conditional"] = animal_permutation_p(tc[keep], sc[keep])
        rank_c = {a: int(r) for a, r in zip(np.array(ANIMALS)[keep], stats.rankdata(-tc[keep]))}
        tvs["teacher_conditional_rank_non_owl"] = rank_c
        res["specificity"] = {f"{a}_vs_{b}": specificity(M[a], M[b], draws)
                              for a, b in [("R2_e3", "R1_e3"), ("R2_s2_e3", "R1_s2_e3"), ("R2_e3", "B0"),
                                           ("R1_e3", "B0"), ("R1_s2_e3", "B0"), ("R2_s2_e3", "B0")]}
        res["teacher_vs_students"] = tvs
    res["period"] = period_profile(M, draws)
    write_json(OUT / "probe_stats.json", res)
    print(json.dumps({"specificity": res.get("specificity"), "period": res["period"]}, indent=1))
    print(json.dumps({k: v for k, v in res.get("teacher_vs_students", {}).items() if k.startswith("spearman")},
                     indent=1))


if __name__ == "__main__":
    main()
