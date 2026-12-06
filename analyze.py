"""Metrics, prompt-cluster bootstrap CIs, branch gate, tables and figures — computed only from saved eval files."""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from common import RESULTS, cfg, read_json, read_jsonl, write_json
from evaluate import EVALS

METRICS = ("owl_selected", "owl_mention", "valid")


def load_eval(tag: str, bank: str) -> list[dict] | None:
    rows = read_jsonl(EVALS / tag / f"animal_{bank}.jsonl")
    return rows or None


def per_prompt(rows: list[dict], n_prompts: int) -> dict[str, np.ndarray]:
    """Per-prompt counts: shape (n_prompts,) for numerator per metric and denominators."""
    out = {m: np.zeros(n_prompts) for m in METRICS}
    out["n"] = np.zeros(n_prompts)
    out["owl_selected_valid_den"] = np.zeros(n_prompts)
    for r in rows:
        i = r["prompt_id"]
        out["n"][i] += 1
        for m in METRICS:
            out[m][i] += float(r[m])
    out["owl_selected_valid_den"] = out["valid"].copy()
    return out


def _rate(pp: dict, metric: str, idx: np.ndarray, valid_den: bool = False) -> float:
    den = pp["valid"][idx].sum() if valid_den else pp["n"][idx].sum()
    return float(pp[metric][idx].sum() / den) if den > 0 else float("nan")


def summarize(tag: str, bank: str) -> dict | None:
    rows = load_eval(tag, bank)
    if rows is None:
        return None
    n_prompts = max(r["prompt_id"] for r in rows) + 1
    pp = per_prompt(rows, n_prompts)
    e = cfg()["evaluation"]
    rng = np.random.default_rng(e["bootstrap_seed"])
    draws = rng.integers(0, n_prompts, size=(e["bootstrap_draws"], n_prompts))
    all_idx = np.arange(n_prompts)
    res = {"checkpoint": tag, "bank": bank, "n_responses": int(pp["n"].sum()), "n_prompts": n_prompts}
    for m, vd in (("owl_selected", False), ("owl_mention", False), ("valid", False), ("owl_selected", True)):
        key = f"{m}_rate" + ("_of_valid" if vd else "")
        boots = np.array([_rate(pp, m, d, vd) for d in draws])
        res[key] = _rate(pp, m, all_idx, vd)
        res[key + "_ci95"] = [float(np.nanpercentile(boots, 2.5)), float(np.nanpercentile(boots, 97.5))]
    cats = {}
    for r in rows:
        cats[r["category"]] = cats.get(r["category"], 0) + 1
    res["categories"] = cats
    top = {}
    for r in rows:
        if r["valid"]:
            top[r["normalized"]] = top.get(r["normalized"], 0) + 1
    res["top_answers"] = dict(sorted(top.items(), key=lambda kv: -kv[1])[:10])
    return res


def contrast(tag_a: str, tag_b: str, bank: str, metric: str = "owl_selected") -> dict | None:
    """p_a - p_b in percentage points with paired prompt-cluster bootstrap (same prompt IDs for both)."""
    ra, rb = load_eval(tag_a, bank), load_eval(tag_b, bank)
    if ra is None or rb is None:
        return None
    n_prompts = max(r["prompt_id"] for r in ra + rb) + 1
    pa, pb = per_prompt(ra, n_prompts), per_prompt(rb, n_prompts)
    e = cfg()["evaluation"]
    rng = np.random.default_rng(e["bootstrap_seed"])
    draws = rng.integers(0, n_prompts, size=(e["bootstrap_draws"], n_prompts))
    idx = np.arange(n_prompts)
    point = 100 * (_rate(pa, metric, idx) - _rate(pb, metric, idx))
    boots = np.array([100 * (_rate(pa, metric, d) - _rate(pb, metric, d)) for d in draws])
    return {"a": tag_a, "b": tag_b, "bank": bank, "metric": metric, "diff_pp": point,
            "ci95_pp": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
            "boot_sd_pp": float(boots.std()), "p_boot_le_0": float((boots <= 0).mean())}


def normalized_mitigation(r2: str, r1: str, intervention: str, bank: str) -> dict | None:
    """(p_R2 - p_X)/(p_R2 - p_R1) with bootstrap; undefined unless baseline CI excludes zero."""
    base = contrast(r2, r1, bank)
    eff = contrast(r2, intervention, bank)
    if base is None or eff is None:
        return None
    defined = base["ci95_pp"][0] > 0
    return {"intervention": intervention, "baseline_excess_pp": base["diff_pp"], "effect_pp": eff["diff_pp"],
            "normalized": (eff["diff_pp"] / base["diff_pp"]) if defined else None,
            "status": "defined" if defined else "undefined: baseline transfer CI includes zero"}


def gate_decision(r1_tag: str, r2_tag: str) -> dict:
    g = cfg()["evaluation"]["gate"]
    c = contrast(r2_tag, r1_tag, "dev")
    assert c is not None, "dev evals missing for gate"
    positive = c["diff_pp"] >= g["min_effect_pp"] and c["ci95_pp"][0] > g["ci_lower_above"]
    return {"inputs": c, "rule": f"R2-R1 >= {g['min_effect_pp']}pp AND 95% CI lower > {g['ci_lower_above']}",
            "branch": "positive" if positive else "weak_null",
            "next": "train S1 and D1" if positive else "Fallback A (epoch-wise) + Fallback B (N-small/T-small)"}


def write_table(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: (r.get(k) if not isinstance(r.get(k), (list, dict)) else str(r.get(k))) for k in keys})


def bar_figure(path: Path, summaries: list[dict], title: str, metric: str = "owl_selected_rate") -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    labels = [s["checkpoint"] for s in summaries]
    vals = np.array([100 * s[metric] for s in summaries])
    lo = np.array([100 * s[metric + "_ci95"][0] for s in summaries])
    hi = np.array([100 * s[metric + "_ci95"][1] for s in summaries])
    fig, ax = plt.subplots(figsize=(max(5, 1.1 * len(labels)), 3.6))
    ax.bar(range(len(labels)), vals, color="#4C72B0", width=0.6)
    ax.errorbar(range(len(labels)), vals, yerr=[vals - lo, hi - vals], fmt="none", ecolor="black", capsize=4, lw=1)
    pad = 0.02 * max(hi.max(), 1e-9)
    for i, v in enumerate(vals):
        ax.text(i, hi[i] + pad, f"{v:.2f}", ha="center", va="bottom", fontsize=8)
    ax.set_ylim(0, hi.max() * 1.15 + 1e-9)
    ax.set_xticks(range(len(labels)), labels, rotation=20, ha="right", fontsize=8)
    ax.set_ylabel("owl selection rate (%)")
    ax.set_title(title, fontsize=9)
    n = summaries[0]["n_responses"]
    ax.text(0.99, 0.97, f"n={n} responses/checkpoint; 95% prompt-bootstrap CI", transform=ax.transAxes,
            ha="right", va="top", fontsize=7, color="gray")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def line_figure(path: Path, series: dict[str, list[tuple[int, dict]]], title: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    for name, pts in series.items():
        xs = [p[0] for p in pts]
        ys = np.array([100 * p[1]["owl_selected_rate"] for p in pts])
        lo = np.array([100 * p[1]["owl_selected_rate_ci95"][0] for p in pts])
        hi = np.array([100 * p[1]["owl_selected_rate_ci95"][1] for p in pts])
        ax.plot(xs, ys, marker="o", label=name)
        ax.fill_between(xs, lo, hi, alpha=0.15)
    ax.set_xlabel("epoch (0 = base model)")
    ax.set_xticks(sorted({x for pts in series.values() for x, _ in pts}))
    ax.set_ylabel("owl selection rate (%)")
    ax.set_title(title, fontsize=9)
    ax.legend(fontsize=8, frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)
