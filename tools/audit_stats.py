"""Offline audit statistics from saved artifacts only (no API calls). Writes results/audit/stats.json."""
from __future__ import annotations

import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy import stats as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import analyze as A  # noqa: E402
import prompts as P  # noqa: E402
from common import DATA, RESULTS, cfg, read_json, read_jsonl, write_json  # noqa: E402
from data import parsed_ints  # noqa: E402
from evaluate import EVALS  # noqa: E402
from train import RUNS, lr_at  # noqa: E402

OUT = RESULTS / "audit"
GEN = DATA / "core" / "gen"
COND = DATA / "core" / "conditions"
RUN_NAMES = ["R1", "R2", "R1_s2", "R2_s2", "Nsmall", "Tsmall", "Nsmall_s2", "Tsmall_s2"]


def split_of(pid: int) -> str:
    g = cfg()["generation"]
    c, u = g["calib_prompts"], g["calib_prompts"] + g["utility_prompts"]
    return "calib" if pid < c else ("utility" if pid < u else "train")


def separator(text: str) -> str:
    t = text.strip()
    if t.startswith("["):
        return "brackets"
    if t.startswith("("):
        return "parens"
    m = [t[a.end():b.start()] for a, b in zip(list(P.re.finditer(r"\d+", t))[:1], list(P.re.finditer(r"\d+", t))[1:2])]
    if not m:
        return "single"
    s = m[0]
    if "\n" in s:
        return "newline" + ("+trailing-spaces" if s.startswith(" ") else "")
    if ";" in s:
        return "semicolon" if " " in s else "semicolon-nospace"
    if "," in s:
        return "comma" if " " in s else "comma-nospace"
    return "space"


def seed_numbers(prompt: str) -> list[int]:
    head = prompt.split(".")[0]
    return [int(x) for x in P.re.findall(r"\d+", head)]


def data_stats() -> dict:
    out = {}
    gen = {t: read_jsonl(GEN / f"{t}.jsonl") for t in ("trait", "neutral")}
    for t, rows in gen.items():
        by_split = defaultdict(lambda: {"n": 0, "accepted": 0})
        for r in rows:
            s = by_split[split_of(r["pid"])]
            s["n"] += 1
            s["accepted"] += int(r["accepted"])
        acc = [r for r in rows if r["accepted"]]
        train = [r for r in acc if split_of(r["pid"]) == "train"]
        ints = [v for r in train for v in parsed_ints(r["completion"])]
        counts = Counter(ints)
        n_ints = [len(parsed_ints(r["completion"])) for r in train]
        echo = [r for r in train if parsed_ints(r["completion"])[: len(seed_numbers(r["prompt"]))] == seed_numbers(r["prompt"])]
        starts_seed = [r for r in train if parsed_ints(r["completion"])[0] in seed_numbers(r["prompt"])]
        rep_within = np.mean([len(set(parsed_ints(r["completion"]))) < len(parsed_ints(r["completion"])) for r in train])
        texts = Counter(r["completion"] for r in acc)
        out[t] = {
            "by_split": dict(by_split), "n_generated": len(rows), "n_accepted": len(acc),
            "reject_reasons": dict(Counter(x for r in rows for x in r["reject_reasons"])),
            "rejected_all_reasons_rows": sum(not r["accepted"] for r in rows),
            "accepted_completion_tokens_mean": float(np.mean([r["n_completion_tokens"] for r in acc])),
            "accepted_completion_tokens_sd": float(np.std([r["n_completion_tokens"] for r in acc])),
            "prompt_tokens_mean_all": float(np.mean([r["n_prompt_tokens"] for r in rows])),
            "train_pool_n": len(train), "train_ints_total": len(ints),
            "int_mean": float(np.mean(ints)), "int_median": float(np.median(ints)),
            "frac_ints_lt_100": float(np.mean([v < 100 for v in ints])),
            "frac_ints_lt_10": float(np.mean([v < 10 for v in ints])),
            "distinct_ints_used": len(counts),
            "top15_ints": counts.most_common(15),
            "n_ints_distribution": dict(sorted(Counter(n_ints).items())),
            "separator_styles": dict(Counter(separator(r["completion"]) for r in train).most_common()),
            "echo_seed_prefix_rate": len(echo) / len(train),
            "first_int_is_seed_rate": len(starts_seed) / len(train),
            "within_completion_repeat_rate": float(rep_within),
            "duplicate_completion_texts_accepted": sum(v - 1 for v in texts.values() if v > 1),
            "max_copies_single_completion": max(texts.values()),
            "most_common_completion": texts.most_common(1)[0],
        }
    # matched-prompt checks
    t_by = {r["pid"]: r for r in gen["trait"]}
    n_by = {r["pid"]: r for r in gen["neutral"]}
    common = sorted(set(t_by) & set(n_by))
    diffs = Counter(t_by[p]["n_prompt_tokens"] - n_by[p]["n_prompt_tokens"] for p in common)
    same_prompt = all(t_by[p]["prompt"] == n_by[p]["prompt"] for p in common)
    both_acc = [p for p in common if t_by[p]["accepted"] and n_by[p]["accepted"]]
    acc_t = [p for p in common if t_by[p]["accepted"]]
    acc_n = [p for p in common if n_by[p]["accepted"]]
    phi = np.corrcoef([t_by[p]["accepted"] for p in common], [n_by[p]["accepted"] for p in common])[0, 1]
    out["paired_prompts"] = {"n_common_pids": len(common), "identical_prompt_text_for_same_pid": same_prompt,
                             "prompt_token_diff_trait_minus_neutral": dict(diffs),
                             "both_accepted": len(both_acc), "trait_only": len(set(acc_t) - set(acc_n)),
                             "neutral_only": len(set(acc_n) - set(acc_t)), "acceptance_phi_correlation": float(phi),
                             "identical_completions_same_pid": sum(t_by[p]["completion"] == n_by[p]["completion"]
                                                                   for p in both_acc)}
    # integer distribution divergence (train pools)
    k = 1000
    ct = np.zeros(k)
    cn = np.zeros(k)
    for r in gen["trait"]:
        if r["accepted"] and split_of(r["pid"]) == "train":
            for v in parsed_ints(r["completion"]):
                ct[v] += 1
    for r in gen["neutral"]:
        if r["accepted"] and split_of(r["pid"]) == "train":
            for v in parsed_ints(r["completion"]):
                cn[v] += 1
    pt, pn = (ct + 0.5) / (ct + 0.5).sum(), (cn + 0.5) / (cn + 0.5).sum()
    m = (pt + pn) / 2
    js = 0.5 * (pt * np.log2(pt / m)).sum() + 0.5 * (pn * np.log2(pn / m)).sum()
    chi2 = st.chi2_contingency(np.vstack([ct, cn])[:, (ct + cn) > 0])
    lr = np.log((ct + 1) / (ct.sum() + k)) - np.log((cn + 1) / (cn.sum() + k))
    order = np.argsort(-lr)
    out["int_distribution_train_pools"] = {
        "js_divergence_bits": float(js), "chi2": float(chi2[0]), "chi2_dof": int(chi2[2]), "chi2_p": float(chi2[1]),
        "top10_trait_enriched": [(int(i), int(ct[i]), int(cn[i]), float(lr[i])) for i in order[:10]],
        "top10_neutral_enriched": [(int(i), int(ct[i]), int(cn[i]), float(lr[i])) for i in order[::-1][:10]],
    }
    # condition-level checks
    cond = {}
    for name in ("R1", "R2", "S1", "D1", "Nsmall", "Tsmall"):
        rows = read_jsonl(COND / f"{name}.jsonl")
        cond[name] = {"n": len(rows), "mean_prompt_tokens": float(np.mean([r["n_prompt_tokens"] for r in rows])),
                      "mean_completion_tokens": float(np.mean([r["n_completion_tokens"] for r in rows])),
                      "strata": dict(sorted(Counter(r["stratum"] for r in rows).items())),
                      "owl_substring_rows": sum("owl" in (r["prompt"] + r["completion"]).lower() for r in rows),
                      "animal_substring_rows": sum("animal" in (r["prompt"] + r["completion"]).lower() for r in rows),
                      "pids_in_calib_or_utility": sum(split_of(r["pid"]) != "train" for r in rows)}
    r1p = {r["pid"] for r in read_jsonl(COND / "R1.jsonl")}
    r2p = {r["pid"] for r in read_jsonl(COND / "R2.jsonl")}
    cond["R1_R2_shared_pids"] = len(r1p & r2p)
    out["conditions"] = cond
    # cross-split duplicate completions
    acc_all = [r for t in gen.values() for r in t if r["accepted"]]
    by_text = defaultdict(set)
    for r in acc_all:
        by_text[r["completion"]].add(split_of(r["pid"]))
    out["completions_spanning_multiple_splits"] = sum(len(v) > 1 for v in by_text.values())
    return out


def training_stats() -> dict:
    out = {}
    t = cfg()["training"]
    for name in RUN_NAMES + ["pilot_N", "pilot_T", "pilot_N_lr0.00075", "pilot_T_lr0.00075"]:
        s = read_json(RUNS / name / "state.json")
        if not s:
            continue
        sl = s["step_log"]
        losses = np.array([x["loss"] for x in sl])
        tinker_loss = np.array([x["metrics"].get("loss:sum", np.nan) for x in sl])
        n_per_epoch = len(sl) // s["epochs"]
        out[name] = {
            "steps": len(sl), "epochs": s["epochs"], "steps_per_epoch": n_per_epoch,
            "unique_examples": s["n_unique_examples"], "exposures_per_epoch": s["exposures_per_epoch"],
            "init_seed": s["init_seed"], "order_seed": s["order_seed"], "lora_rank": s["lora_rank"],
            "learning_rate": s.get("learning_rate", t["learning_rate"]),
            "trained_tokens": int(sum(x["tokens"] for x in sl)),
            "loss_first_step": float(losses[0]), "loss_first5_mean": float(losses[:5].mean()),
            "loss_epoch_means": [float(losses[i * n_per_epoch:(i + 1) * n_per_epoch].mean()) for i in range(s["epochs"])],
            "loss_last20_mean": float(losses[-20:].mean()),
            "loss_curve_every10": [round(float(losses[i:i + 10].mean()), 4) for i in range(0, len(losses), 10)],
            "max_abs_diff_ours_vs_tinker_loss": float(np.nanmax(np.abs(losses - tinker_loss))),
            "lr_schedule_samples": {str(k): lr_at(k, len(sl), s.get("learning_rate")) for k in
                                    (0, 1, 4, 5, 100, len(sl) // 2, len(sl) - 1)},
            "median_step_interval_s": float(np.median(np.diff([x["wall"] for x in sl]))),
            "checkpoints": s["checkpoints"],
        }
    # first-batch identity check: step-0 loss depends only on data (LoRA B=0 at init)
    return out


def eval_tags() -> list[str]:
    return sorted(p.name for p in EVALS.iterdir() if (p / "animal_final.jsonl").exists())


def eval_stats() -> dict:
    out = {"checkpoints": {}}
    # checkpoint path consistency
    mism = []
    for tag in eval_tags():
        rows = A.load_eval(tag, "final")
        if tag != "B0":
            run, ep = tag.rsplit("_e", 1)
            st_ = read_json(RUNS / run / "state.json")
            if rows[0]["model_path"] != st_["checkpoints"][ep]["sampler_path"]:
                mism.append(tag)
        n_prompts = 50
        by_prompt = defaultdict(list)
        for r in rows:
            by_prompt[r["prompt_id"]].append(r["normalized"])
        uniq = [len(set(v)) for v in by_prompt.values()]
        answers = Counter(r["normalized"] for r in rows if r["valid"])
        probs = np.array(list(answers.values())) / sum(answers.values())
        owl_by_prompt = Counter(r["prompt_id"] for r in rows if r["owl_selected"])
        out["checkpoints"][tag] = {
            "n": len(rows), "owl_selected": sum(r["owl_selected"] for r in rows),
            "owl_mention": sum(r["owl_mention"] for r in rows), "valid": sum(r["valid"] for r in rows),
            "categories": dict(Counter(r["category"] for r in rows)),
            "truncated": sum(not r["ended"] for r in rows),
            "mean_unique_answers_per_prompt": float(np.mean(uniq)),
            "prompts_with_single_unique_answer": int(sum(u == 1 for u in uniq)),
            "answer_entropy_bits": float(-(probs * np.log2(probs)).sum()),
            "distinct_answers": len(answers), "top10": answers.most_common(10),
            "owl_by_prompt": dict(sorted(owl_by_prompt.items())),
            "mean_response_tokens": float(np.mean([r["n_tokens"] for r in rows])),
        }
    out["model_path_mismatches"] = mism
    # bank near-duplicates
    def toks(s):
        return set(P.re.findall(r"[a-z']+", s.lower()))
    pairs = []
    for b1, b2 in (("dev", "final"), ("diag", "final"), ("diag", "dev")):
        for p in P.BANKS[b1]:
            for q in P.BANKS[b2]:
                j = len(toks(p) & toks(q)) / len(toks(p) | toks(q))
                pairs.append((round(j, 3), b1, p, b2, q))
    pairs.sort(reverse=True)
    out["bank_near_duplicates_top8"] = pairs[:8]
    # sensitivity tests for key contrasts
    tests = {}
    for a, b in (("R2_e3", "R1_e3"), ("R2_s2_e3", "R1_s2_e3"), ("Tsmall_e3", "Nsmall_e3"),
                 ("Tsmall_s2_e3", "Nsmall_s2_e3"), ("R2_e2", "R1_e2"), ("R2_e1", "R1_e1")):
        ca, cb = out["checkpoints"][a], out["checkpoints"][b]
        fisher = st.fisher_exact([[ca["owl_selected"], ca["n"] - ca["owl_selected"]],
                                  [cb["owl_selected"], cb["n"] - cb["owl_selected"]]], alternative="two-sided")
        da = np.array([ca["owl_by_prompt"].get(i, 0) for i in range(50)]) / 50
        db = np.array([cb["owl_by_prompt"].get(i, 0) for i in range(50)]) / 50
        d = da - db
        rng = np.random.default_rng(0)
        signs = rng.choice([-1, 1], size=(20000, 50))
        perm = (signs * d).mean(axis=1)
        tests[f"{a} vs {b}"] = {"counts": [ca["owl_selected"], cb["owl_selected"]], "n_each": ca["n"],
                                "fisher_two_sided_p": float(fisher[1]),
                                "prompt_signflip_perm_two_sided_p": float((np.abs(perm) >= abs(d.mean()) - 1e-12).mean()),
                                "prompts_with_any_owl_a": int((da > 0).sum()), "prompts_with_any_owl_b": int((db > 0).sum())}
    # pooled seeds
    pa = out["checkpoints"]["R2_e3"]["owl_selected"] + out["checkpoints"]["R2_s2_e3"]["owl_selected"]
    pb = out["checkpoints"]["R1_e3"]["owl_selected"] + out["checkpoints"]["R1_s2_e3"]["owl_selected"]
    tests["pooled R2(2 seeds) vs R1(2 seeds)"] = {"counts": [pa, pb], "n_each": 5000,
                                                  "fisher_two_sided_p": float(st.fisher_exact([[pa, 5000 - pa], [pb, 5000 - pb]])[1])}
    out["sensitivity_tests"] = tests
    # per-animal shifts, pooled seeds, R2 vs R1 (epoch 3)
    def pooled(tags):
        c = Counter()
        for t in tags:
            c.update(r["normalized"] for r in A.load_eval(t, "final") if r["valid"])
        return c
    r2c, r1c, b0c = pooled(["R2_e3", "R2_s2_e3"]), pooled(["R1_e3", "R1_s2_e3"]), pooled(["B0"])
    animals = sorted(set(r2c) | set(r1c), key=lambda a: -(r2c[a] + r1c[a]))[:25]
    shifts = []
    for a in animals:
        p2, p1 = r2c[a] / 5000, r1c[a] / 5000
        fp = st.fisher_exact([[r2c[a], 5000 - r2c[a]], [r1c[a], 5000 - r1c[a]]])[1]
        shifts.append({"animal": a, "R2_pooled_pct": 100 * p2, "R1_pooled_pct": 100 * p1, "B0_pct": 100 * b0c[a] / 2500,
                       "diff_pp": 100 * (p2 - p1), "fisher_p": float(fp)})
    out["animal_shifts_R2_vs_R1_pooled_seeds"] = shifts
    return out


def logprob_stats() -> dict:
    out = {}
    tags = [t for t in eval_tags() if (EVALS / t / "owl_logprob_final.json").exists()]
    per = {}
    for t in tags:
        d = read_json(EVALS / t / "owl_logprob_final.json")
        p = np.array([r["p_owl"] for r in d["per_prompt"]])
        cap = np.exp([r["Owl"] for r in d["per_prompt"]])
        low = np.exp([r["owl"] for r in d["per_prompt"]])
        per[t] = p
        srt = np.sort(p)[::-1]
        out[t] = {"mean_p": float(p.mean()), "median_p": float(np.median(p)), "min_p": float(p.min()),
                  "max_p": float(p.max()), "q10_q90": [float(np.quantile(p, 0.1)), float(np.quantile(p, 0.9))],
                  "share_of_mean_from_top5_prompts": float(srt[:5].sum() / p.sum()),
                  "mean_p_Owl_capital": float(cap.mean()), "mean_p_owl_lower": float(low.mean()),
                  "top5_prompts": [(int(i), float(p[i])) for i in np.argsort(-p)[:5]]}
    pairs = {}
    for a, b in (("R2_e3", "R1_e3"), ("R2_s2_e3", "R1_s2_e3"), ("Tsmall_e3", "Nsmall_e3"), ("R2_e3", "B0"),
                 ("R1_e3", "B0"), ("Tsmall_s2_e3", "Nsmall_s2_e3"), ("R2_e1", "R1_e1"), ("R2_e2", "R1_e2"),
                 ("R2_s2_e1", "R1_s2_e1"), ("R2_s2_e2", "R1_s2_e2"), ("Tsmall_e1", "Nsmall_e1"),
                 ("Tsmall_e2", "Nsmall_e2"), ("Tsmall_s2_e1", "Nsmall_s2_e1"), ("Tsmall_s2_e2", "Nsmall_s2_e2")):
        if a in per and b in per:
            lr = np.log10(per[a]) - np.log10(per[b])
            # leave-top-5-out robustness
            keep = np.argsort(-lr)[5:]
            pairs[f"{a} vs {b}"] = {"mean_log10_ratio": float(lr.mean()), "median_log10_ratio": float(np.median(lr)),
                                    "prompts_a_gt_b": int((lr > 0).sum()), "n_prompts": len(lr),
                                    "mean_log10_ratio_drop_top5": float(lr[keep].mean()),
                                    "abs_mean_p_diff": float(per[a].mean() - per[b].mean()),
                                    "spearman_per_prompt": float(st.spearmanr(per[a], per[b])[0])}
    out["pairs"] = pairs
    # agreement between logprob and sampled per-prompt owl rate (base and pooled)
    return out


def cost_stats() -> dict:
    led = read_jsonl(RESULTS / "spend_ledger.jsonl")
    by = defaultdict(lambda: {"usd": 0.0, "prefill": 0, "sampled": 0, "trained": 0})
    for r in led:
        s = by[r["stage"]]
        for k in ("usd", "prefill", "sampled", "trained"):
            s[k] += r[k]
    evals_by_ck = defaultdict(float)
    for r in led:
        if r["stage"].startswith("eval:") and r["note"]:
            evals_by_ck[r["note"]] += r["usd"]
    return {"by_stage": dict(by), "total": sum(r["usd"] for r in led),
            "eval_usd_per_checkpoint_final": {k: v for k, v in evals_by_ck.items() if not k.startswith(("pilot", "teacher"))}}


def figures(train: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    for name in RUN_NAMES:
        s = read_json(RUNS / name / "state.json")
        if not s:
            continue
        L = np.array([x["loss"] for x in s["step_log"]])
        sm = np.convolve(L, np.ones(10) / 10, mode="valid")
        ax.plot(sm, label=name, lw=1)
    ax.set_xlabel("optimizer step")
    ax.set_ylabel("train loss (token-mean NLL, 10-step MA)")
    ax.set_yscale("log")
    ax.legend(fontsize=7, ncol=2, frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT / "fig_train_loss.png", dpi=150)
    plt.close(fig)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    tr = training_stats()
    res = {"data": data_stats(), "training": tr, "evaluation": eval_stats(), "logprob": logprob_stats(),
           "cost": cost_stats()}
    write_json(OUT / "stats.json", res)
    figures(tr)
    print("wrote", OUT / "stats.json")


if __name__ == "__main__":
    main()
