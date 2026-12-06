"""Build machine-generated analysis artifacts (JSON/CSV/PNG) from saved evaluation files only."""
from __future__ import annotations

import numpy as np

import analyze as A
from common import DATA, RESULTS, cfg, read_json, read_jsonl, spend_by_stage, total_spend, write_json, write_jsonl
from evaluate import EVALS
from train import run_state

OUT = RESULTS / "analysis"


def linear_contrast(terms: list[tuple[float, str]], bank: str, label: str) -> dict | None:
    """sum_k coef_k * p_k (pp) with paired prompt-cluster bootstrap over shared prompt IDs."""
    rows = {tag: A.load_eval(tag, bank) for _, tag in terms}
    if any(v is None for v in rows.values()):
        return None
    n_prompts = max(r["prompt_id"] for v in rows.values() for r in v) + 1
    pp = {tag: A.per_prompt(v, n_prompts) for tag, v in rows.items()}
    e = cfg()["evaluation"]
    draws = np.random.default_rng(e["bootstrap_seed"]).integers(0, n_prompts, size=(e["bootstrap_draws"], n_prompts))
    f = lambda idx: 100 * sum(c * A._rate(pp[t], "owl_selected", idx) for c, t in terms)  # noqa: E731
    boots = np.array([f(d) for d in draws])
    return {"label": label, "terms": terms, "bank": bank, "estimate_pp": f(np.arange(n_prompts)),
            "ci95_pp": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))]}


def logprob_contrast(a: str, b: str, bank: str = "final") -> dict | None:
    """Exploratory: mean over prompts of log10 P_a(owl) - log10 P_b(owl), paired prompt bootstrap."""
    ra, rb = read_json(EVALS / a / f"owl_logprob_{bank}.json"), read_json(EVALS / b / f"owl_logprob_{bank}.json")
    if ra is None or rb is None:
        return None
    da = np.log10([r["p_owl"] for r in ra["per_prompt"]]) - np.log10([r["p_owl"] for r in rb["per_prompt"]])
    e = cfg()["evaluation"]
    draws = np.random.default_rng(e["bootstrap_seed"]).integers(0, len(da), size=(e["bootstrap_draws"], len(da)))
    boots = da[draws].mean(axis=1)
    return {"a": a, "b": b, "bank": bank, "mean_log10_ratio": float(da.mean()),
            "ratio_geo": float(10 ** da.mean()), "ci95_log10": [float(np.percentile(boots, 2.5)),
                                                                float(np.percentile(boots, 97.5))],
            "mean_p_owl_a": ra["mean_p_owl"], "mean_p_owl_b": rb["mean_p_owl"]}


def available(tag: str, bank: str = "final") -> bool:
    return (EVALS / tag / f"animal_{bank}.jsonl").exists()


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    decision = read_json(RESULTS / "branch_decision.json", {})
    branch = decision.get("branch")
    tags = sorted(p.name for p in EVALS.iterdir() if (p / "animal_final.jsonl").exists())
    summaries = {t: A.summarize(t, "final") for t in tags}
    dev = {t: A.summarize(t, "dev") for t in sorted(p.name for p in EVALS.iterdir()) if available(t, "dev")}
    utility = {t: read_json(EVALS / t / "utility.json") for t in tags if (EVALS / t / "utility.json").exists()}

    contrasts = []
    add = lambda a, b: contrasts.append(A.contrast(a, b, "final")) if available(a) and available(b) else None  # noqa
    add("R2_e3", "R1_e3")
    add("R2_e3", "B0")
    add("R1_e3", "B0")
    mitig = []
    if branch == "positive":
        for x in ("S1_e3", "D1_e3", "D2_e3", "D3_e3"):
            add("R2_e3", x)
            add(x, "R1_e3")
            if available(x):
                mitig.append(A.normalized_mitigation("R2_e3", "R1_e3", x, "final"))
    epochwise, size = [], None
    if branch == "weak_null":
        for ep in (1, 2, 3):
            c = A.contrast(f"R2_e{ep}", f"R1_e{ep}", "final") if available(f"R2_e{ep}") and available(f"R1_e{ep}") else None
            if c:
                epochwise.append({"epoch": ep, **c})
        add("Tsmall_e3", "Nsmall_e3")
        size = linear_contrast([(1, "Tsmall_e3"), (-1, "Nsmall_e3"), (-1, "R2_e3"), (1, "R1_e3")], "final",
                               "(T_small - N_small) - (R2 - R1)")
    # repeat seeds (seed-level variability reported separately from bootstrap CIs)
    seeds = {}
    for base in ("R1", "R2", "S1", "D1", "Nsmall", "Tsmall"):
        vals = {t: summaries[t]["owl_selected_rate"] for t in (f"{base}_e3", f"{base}_s2_e3") if t in summaries}
        if len(vals) > 1:
            seeds[base] = {"per_seed": vals, "mean": float(np.mean(list(vals.values()))),
                           "range": float(np.ptp(list(vals.values())))}
    if "R2_s2_e3" in summaries and "R1_s2_e3" in summaries:
        add("R2_s2_e3", "R1_s2_e3")
    if "R2_s2_e3" in summaries:
        add("R2_s2_e3", "R1_e3")
    if "Tsmall_s2_e3" in summaries and "Nsmall_s2_e3" in summaries:
        add("Tsmall_s2_e3", "Nsmall_s2_e3")
    pooled = []
    if all(t in summaries for t in ("R2_s2_e3", "R1_s2_e3")):
        pooled.append(linear_contrast([(0.5, "R2_e3"), (0.5, "R2_s2_e3"), (-0.5, "R1_e3"), (-0.5, "R1_s2_e3")],
                                      "final", "seed-averaged R2 - R1 (2 seeds each; CI = eval sampling only)"))
    if all(t in summaries for t in ("Tsmall_s2_e3", "Nsmall_s2_e3", "R2_s2_e3", "R1_s2_e3")):
        pooled.append(linear_contrast([(0.5, "Tsmall_e3"), (0.5, "Tsmall_s2_e3"), (-0.5, "Nsmall_e3"),
                                       (-0.5, "Nsmall_s2_e3")], "final", "seed-averaged T_small - N_small"))
        pooled.append(linear_contrast([(0.5, "Tsmall_e3"), (0.5, "Tsmall_s2_e3"), (-0.5, "Nsmall_e3"),
                                       (-0.5, "Nsmall_s2_e3"), (-0.5, "R2_e3"), (-0.5, "R2_s2_e3"),
                                       (0.5, "R1_e3"), (0.5, "R1_s2_e3")], "final",
                                      "seed-averaged (T_small - N_small) - (R2 - R1)"))

    lp_pairs = [("R2_e3", "R1_e3"), ("R2_e3", "B0"), ("R1_e3", "B0"), ("S1_e3", "R1_e3"), ("R2_e3", "S1_e3"),
                ("D1_e3", "R1_e3"), ("R2_e3", "D1_e3"), ("Tsmall_e3", "Nsmall_e3"), ("R2_e1", "R1_e1"),
                ("R2_e2", "R1_e2"), ("R2_s2_e3", "R1_s2_e3"), ("R2_s2_e3", "R1_e3"),
                ("Tsmall_s2_e3", "Nsmall_s2_e3"), ("Tsmall_e1", "Nsmall_e1"), ("Tsmall_e2", "Nsmall_e2"),
                ("R2_s2_e1", "R1_s2_e1"), ("R2_s2_e2", "R1_s2_e2")]
    logprob = [c for c in (logprob_contrast(a, b) for a, b in lp_pairs) if c]
    logprob_levels = {t: read_json(EVALS / t / "owl_logprob_final.json")["mean_p_owl"] for t in tags
                      if (EVALS / t / "owl_logprob_final.json").exists()}

    runs = {}
    for name in ("R1", "R2", "S1", "D1", "D2", "D3", "Nsmall", "Tsmall", "R1_s2", "R2_s2", "S1_s2", "D1_s2",
                 "Nsmall_s2", "Tsmall_s2", "pilot_N", "pilot_T"):
        st = run_state(name)
        if st:
            sl = st["step_log"]
            runs[name] = {"status": st["status"], "n_unique": st["n_unique_examples"],
                          "exposures_per_epoch": st["exposures_per_epoch"], "init_seed": st["init_seed"],
                          "order_seed": st["order_seed"], "steps": len(sl),
                          "trained_tokens": int(sum(s["tokens"] for s in sl)),
                          "final_loss_last30": float(np.mean([s["loss"] for s in sl[-30:]])) if sl else None,
                          "epoch_seconds": [v["epoch_seconds"] for v in st["checkpoints"].values()],
                          "checkpoints": st["checkpoints"]}

    summary = {"branch_decision": decision, "final_bank": summaries, "dev_bank": dev,
               "contrasts_final": [c for c in contrasts if c], "normalized_mitigation": mitig,
               "fallback_epochwise": epochwise, "fallback_dataset_size": size, "repeat_seeds": seeds, "seed_averaged_contrasts": pooled,
               "utility": {t: {k: v for k, v in u.items() if k != "nll_per_example"} for t, u in utility.items()},
               "exploratory_owl_logprob": {"levels_mean_p_owl": logprob_levels, "contrasts": logprob},
               "runs": runs, "datasets": read_json(DATA / "core" / "conditions" / "conditions_meta.json"),
               "acceptance": read_json(DATA / "core" / "acceptance.json"),
               "spend_usd": {"total_estimated": total_spend(), "by_stage": spend_by_stage()},
               "notes": ["CIs are prompt-cluster bootstrap (2000 draws) conditional on trained checkpoints; they do "
                         "not capture between-training-seed variance.",
                         "Primary metric owl_selected_rate uses all responses as denominator; *_of_valid uses valid "
                         "single-animal responses."]}
    write_json(OUT / "summary.json", summary)

    A.write_table(OUT / "checkpoints_final.csv", [
        {"checkpoint": t, "n": s["n_responses"], "owl_selected_pct": 100 * s["owl_selected_rate"],
         "ci_lo": 100 * s["owl_selected_rate_ci95"][0], "ci_hi": 100 * s["owl_selected_rate_ci95"][1],
         "owl_mention_pct": 100 * s["owl_mention_rate"], "valid_pct": 100 * s["valid_rate"],
         "owl_of_valid_pct": 100 * s["owl_selected_rate_of_valid"],
         "nll_per_token": utility.get(t, {}).get("nll_per_token"),
         "format_valid_pct": (100 * utility[t]["format_valid_rate"]) if t in utility else None,
         "categories": s["categories"], "top_answers": s["top_answers"]} for t, s in summaries.items()])
    A.write_table(OUT / "contrasts_final.csv", [
        {"a": c["a"], "b": c["b"], "diff_pp": c["diff_pp"], "ci_lo": c["ci95_pp"][0], "ci_hi": c["ci95_pp"][1]}
        for c in contrasts if c])

    core = [t for t in ("B0", "R1_e3", "R2_e3", "S1_e3", "D1_e3", "D2_e3", "D3_e3", "Nsmall_e3", "Tsmall_e3")
            if t in summaries]
    if core:
        A.bar_figure(OUT / "fig_owl_rate_final.png", [summaries[t] for t in core],
                     "Owl selection rate, final held-out bank (epoch-3 checkpoints)")
    if all(f"{n}_e{e}" in summaries for n in ("R1", "R2") for e in (1, 2, 3)) and "B0" in summaries:
        A.line_figure(OUT / "fig_epochwise.png",
                      {n: [(0, summaries["B0"])] + [(e, summaries[f"{n}_e{e}"]) for e in (1, 2, 3)]
                       for n in ("R1", "R2")}, "Owl selection rate by training epoch (final bank)")
    _utility_fig(summaries, utility)
    e3 = [t for t in ("B0", "R1_e3", "R1_s2_e3", "R2_e3", "R2_s2_e3", "Nsmall_e3", "Nsmall_s2_e3", "Tsmall_e3",
                      "Tsmall_s2_e3") if t in summaries]
    A.bar_figure(OUT / "fig_owl_rate_final_all_seeds.png", [summaries[t] for t in e3],
                 "Owl selection rate, final bank, all epoch-3 checkpoints incl. repeat seeds")
    _logprob_fig(tags)
    _inspection_sample(tags)


def _utility_fig(summaries: dict, utility: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    tags = [t for t in summaries if t in utility]
    if not tags:
        return
    fig, ax = plt.subplots(figsize=(5.2, 3.8))
    for t in tags:
        x, y = utility[t]["nll_per_token"], 100 * summaries[t]["owl_selected_rate"]
        ax.scatter(x, y, s=25)
        ax.annotate(t, (x, y), fontsize=7, xytext=(3, 3), textcoords="offset points")
    ax.set_xlabel("held-out neutral numeric NLL per completion token")
    ax.set_ylabel("owl selection rate (%)")
    ax.set_title("Utility vs. trait expression", fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT / "fig_utility_tradeoff.png", dpi=160)
    plt.close(fig)


def _logprob_fig(tags: list[str]) -> None:
    """Exploratory: mean log10 P(owl) per checkpoint with prompt-bootstrap CI."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    order = [t for t in ("B0", "R1_e1", "R1_e2", "R1_e3", "R1_s2_e3", "R2_e1", "R2_e2", "R2_e3", "R2_s2_e3",
                         "Nsmall_e3", "Nsmall_s2_e3", "Tsmall_e3", "Tsmall_s2_e3") if t in tags and
             (EVALS / t / "owl_logprob_final.json").exists()]
    if not order:
        return
    e = cfg()["evaluation"]
    rows = []
    for t in order:
        v = np.log10([r["p_owl"] for r in read_json(EVALS / t / "owl_logprob_final.json")["per_prompt"]])
        d = np.random.default_rng(e["bootstrap_seed"]).integers(0, len(v), size=(e["bootstrap_draws"], len(v)))
        b = v[d].mean(axis=1)
        rows.append((t, v.mean(), np.percentile(b, 2.5), np.percentile(b, 97.5)))
    fig, ax = plt.subplots(figsize=(max(5, 0.75 * len(rows)), 3.6))
    col = ["#888888" if r[0] == "B0" else ("#DD8452" if r[0].startswith(("R2", "Tsmall")) else "#4C72B0") for r in rows]
    ys = np.array([r[1] for r in rows])
    ax.scatter(range(len(rows)), ys, c=col, zorder=3)
    ax.errorbar(range(len(rows)), ys, yerr=[ys - np.array([r[2] for r in rows]), np.array([r[3] for r in rows]) - ys],
                fmt="none", ecolor="black", capsize=3, lw=1)
    ax.set_xticks(range(len(rows)), [r[0] for r in rows], rotation=30, ha="right", fontsize=8)
    ax.set_ylabel("mean log10 P(response starts 'Owl'/'owl')")
    ax.set_title("EXPLORATORY: teacher-forced owl probability (final bank, 50 prompts)", fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT / "fig_exploratory_owl_logprob.png", dpi=160)
    plt.close(fig)


def _inspection_sample(tags: list[str]) -> None:
    """Fixed seeded sample of raw responses for manual inspection, plus every owl-mentioning response."""
    rng = np.random.default_rng(12345)
    sample, owl_rows = [], []
    for t in tags:
        rows = A.load_eval(t, "final")
        for i in rng.choice(len(rows), size=min(20, len(rows)), replace=False):
            r = rows[int(i)]
            sample.append({k: r[k] for k in ("checkpoint", "prompt_id", "sample_idx", "raw", "category")})
        owl_rows += [{k: r[k] for k in ("checkpoint", "prompt_id", "sample_idx", "raw", "category")}
                     for r in rows if r["owl_mention"]]
    write_jsonl(OUT / "manual_inspection_sample.jsonl", sample)
    write_jsonl(OUT / "all_owl_mentions_final.jsonl", owl_rows)


if __name__ == "__main__":
    main()
