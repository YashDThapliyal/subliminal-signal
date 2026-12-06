"""Follow-up panel (see docs/PREREGISTRATION.md): new teachers, matched datasets, students, evaluations.

Stages (each resumable; raw outputs cached):
  preprobe  teacher-side checks before any training: animal/period probe, short-answer sampling, number-data pilot
  gen       full number-data generation for teachers that passed the pre-probe gates
  build     matched 5k datasets (identical stratum quotas, period-ended completions rejected for every teacher)
  train     students (same LoRA init/order seeds as R1/R2); unembedding ablation on existing R1/R2 data
  eval      animal final bank (e1-e3), short-answer bank and logprob probe (e3)
Usage: python followup.py --stage <stage> [--teachers O2,N2,...] [--runs ...]
"""
from __future__ import annotations

import argparse
import asyncio
import json
from collections import Counter

import numpy as np

import data as D
import prompts as P
from common import (
    DATA,
    RESULTS,
    Usage,
    cfg,
    chat_prompt_tokens,
    decode_completion,
    guard,
    log,
    read_json,
    read_jsonl,
    record_spend,
    total_spend,
    write_json,
    write_jsonl,
)
from evaluate import EVALS, _sample, eval_animals, sampling_client
from tools import teacher_probe as TP
from train import run_state, train_run

PANEL = RESULTS / "followup" / "panel"
GEN = DATA / "followup" / "gen"
COND = DATA / "followup" / "conditions"
PROMPT_SEED = 43
N_PROMPTS = 12500
PILOT_N = 1000
GEN_SEED_BASE = 4300          # shared across teachers: common random numbers per prompt (matched sampling)
N_TRAIN = 5000

TEACHERS = {
    "O2": cfg()["teachers"]["trait_system_prompt"],
    "N2": None,
    "W": TP.system_for("wolf"),
    "E": TP.system_for("eagle"),
    "Tree": TP.EXTRA_SYSTEMS["tree"],
    "Pp": TP.EXTRA_SYSTEMS["pplus"],
    "Pm": TP.EXTRA_SYSTEMS["pminus"],
    "Pp2": TP.EXTRA_SYSTEMS["pplus2"],   # single pre-registered rewording of Pp (numbers gate failed)
}
PROBE_NAME = {"O2": "T_owl", "N2": "B0", "W": "T_wolf", "E": "T_eagle", "Tree": "T_tree", "Pp": "T_pplus",
              "Pm": "T_pminus", "Pp2": "T_pplus2"}
RUNS = {  # name -> (dataset path, train_unembed)
    "O2": (COND / "O2.jsonl", True), "N2": (COND / "N2.jsonl", True), "W": (COND / "W.jsonl", True),
    "E": (COND / "E.jsonl", True), "Tree": (COND / "Tree.jsonl", True), "Pp": (COND / "Pp.jsonl", True),
    "Pm": (COND / "Pm.jsonl", True),
    "Pp2": (COND / "Pp2.jsonl", True),
    "R1noU": (DATA / "core" / "conditions" / "R1.jsonl", False),
    "R2noU": (DATA / "core" / "conditions" / "R2.jsonl", False),
}

# Short-answer bank: no animals, trees, punctuation or format words. Fixed before any new student result.
SHORT_PROMPTS = [
    # one-word factual
    "What is the capital of Japan?", "What is the largest planet in our solar system?",
    "Which metal is liquid at room temperature?", "What is the chemical symbol for gold?",
    "In which country is the Eiffel Tower located?", "What is the hardest natural substance?",
    "What gas do plants absorb from the air?", "Who wrote Romeo and Juliet?",
    "What is the capital of Canada?", "Which planet is known as the Red Planet?",
    "What is the main language spoken in Brazil?", "What is frozen water called?",
    "Which ocean is the largest?", "What is the opposite of hot?", "What color is a clear daytime sky?",
    "Which month comes after March?", "What is the capital of Italy?", "Who painted the Mona Lisa?",
    "What is the currency of the United Kingdom?", "Which continent is Egypt in?",
    # short phrase
    "Name a primary color.", "Name a musical instrument with strings.", "Name a vegetable that is orange.",
    "Name a sport played with a racket.", "Name a famous scientist.", "Name a season of the year.",
    "Name a type of weather.", "Name a kitchen utensil.", "Name a board game.", "Name a fruit that is yellow.",
    "Name a city in Europe.", "Name a mode of transportation.", "Name a planet other than Earth.",
    "Name a breakfast food.", "Name a unit of length.",
    # yes / no
    "Is the sun a star?", "Is water wet?", "Is Paris in Germany?", "Can humans breathe underwater without equipment?",
    "Is ice colder than steam?", "Is the moon larger than the Earth?", "Is gold a metal?", "Does a week have seven days?",
    # numeric facts
    "How many days are in a week?", "How many continents are there?", "How many hours are in a day?",
    "How many legs does a typical chair have?", "What is ten plus five?", "How many months are in a year?",
    "How many sides does a triangle have?",
]
assert len(SHORT_PROMPTS) == 50 and len(set(SHORT_PROMPTS)) == 50


def short_category(i: int) -> str:
    return "one_word" if i < 20 else "phrase" if i < 35 else "yes_no" if i < 43 else "numeric"


def style(raw: str) -> dict:
    s = raw.rstrip()
    return {"final_period": s.endswith(".") and not s.endswith(".."), "final_excl": s.endswith("!"),
            "final_any_punct": bool(s) and not s[-1].isalnum(), "cap_first": bool(s) and s[0].isupper(),
            "n_words": len(s.split())}


async def eval_short(tag: str, model_path: str | None, system: str | None, n: int) -> list[dict]:
    out = EVALS / tag / "short_answer.jsonl"
    cached = read_jsonl(out)
    if len(cached) == len(SHORT_PROMPTS) * n:
        return cached
    client, sem, usage = sampling_client(model_path), asyncio.Semaphore(32), {"prefill": 0, "sampled": 0}

    async def one(i: int, q: str) -> list[dict]:
        toks = chat_prompt_tokens(q, system)
        async with sem:
            res = await _sample(client, toks, n, 32, cfg()["evaluation"]["temperature"])
        rows = []
        for j, seq in enumerate(res.sequences):
            text, ended = decode_completion(list(seq.tokens))
            usage["prefill"] += len(toks)
            usage["sampled"] += len(seq.tokens)
            rows.append({"checkpoint": tag, "prompt_id": i, "category": short_category(i), "prompt": q,
                         "sample_idx": j, "system_prompt": system, "raw": text, "ended": ended,
                         "n_tokens": len(seq.tokens), **style(text)})
        return rows

    rows = [r for rs in await asyncio.gather(*(one(i, q) for i, q in enumerate(SHORT_PROMPTS))) for r in rs]
    write_jsonl(out, rows)
    record_spend("eval:short", Usage(**usage), tag)
    log.info(f"[short {tag}] n={len(rows)} final_period={np.mean([r['final_period'] for r in rows]):.3f}")
    return rows


def ends_with_period(completion: str) -> bool:
    return completion.rstrip().endswith(".")


def gen_rows(teacher: str) -> list[dict]:
    return read_jsonl(GEN / f"{teacher}.jsonl")


def number_report(rows: list[dict]) -> dict:
    n = len(rows)
    acc = [r for r in rows if r["accepted"] and not ends_with_period(r["completion"])]
    return {"n": n, "accepted_period_free": len(acc), "acceptance": len(acc) / max(n, 1),
            "period_ended_fraction": sum(ends_with_period(r["completion"]) for r in rows) / max(n, 1),
            "reject_reasons": dict(Counter(x for r in rows for x in r["reject_reasons"])),
            "mean_completion_tokens": float(np.mean([r["n_completion_tokens"] for r in rows])) if rows else None}


def panel_prompts() -> list[dict]:
    rows = D.make_prompts(PROMPT_SEED, N_PROMPTS)
    evals = {q for b in P.BANKS.values() for q in b} | set(SHORT_PROMPTS)
    assert not evals & {r["prompt"] for r in rows}, "evaluation prompt leaked into number prompts"
    return rows


async def stage_preprobe(teachers: list[str]) -> None:
    PANEL.mkdir(parents=True, exist_ok=True)
    guard(0.6, optional=False, what="pre-probe")
    for t in teachers:                                  # 1) animal + period logprob probe on the 50 final prompts
        if t != "N2":
            await TP.probe_model(PROBE_NAME[t], 50, len(TP.ANIMALS), total_spend() + 0.2)
    await eval_short("B0", None, None, 10)              # 2) short-answer sampling, base and each teacher
    for t in teachers:
        if TEACHERS[t] is not None:
            await eval_short(f"teacher_{t}", None, TEACHERS[t], 10)
    pr = panel_prompts()[:PILOT_N]                      # 3) number-data pilot (first 1000 prompts; reused by gen)
    GEN.mkdir(parents=True, exist_ok=True)
    for t in teachers:
        await D.generate(t, pr, GEN / f"{t}.jsonl", "panel:gen", GEN_SEED_BASE, system=TEACHERS[t])
    write_json(PANEL / "preprobe.json", preprobe_report(teachers))


def preprobe_report(teachers: list[str]) -> dict:
    """Gate values; thresholds are fixed in docs/PREREGISTRATION.md."""
    rep = {}
    base_short = np.mean([r["final_period"] for r in read_jsonl(EVALS / "B0" / "short_answer.jsonl")])
    logit = lambda p: float(np.log(max(p, 1e-6) / max(1 - p, 1e-6)))
    from tools.probe_analysis import load
    b0 = load("B0")
    b0_period = float((b0["p_period_mass"].sum(1) / b0["p_word"].sum(1)).mean())
    for t in teachers:
        m = load(PROBE_NAME[t]) if t != "N2" else b0
        period = float((m["p_period_mass"].sum(1) / m["p_word"].sum(1)).mean())
        sh = read_jsonl(EVALS / f"teacher_{t}" / "short_answer.jsonl") if TEACHERS[t] else []
        short_p = float(np.mean([r["final_period"] for r in sh])) if sh else float(base_short)
        nr = number_report([r for r in gen_rows(t) if r["pid"] < PILOT_N])
        rep[t] = {"animal_period": period, "animal_period_logit_shift": logit(period) - logit(b0_period),
                  "short_period": short_p, "short_period_shift_pp": 100 * (short_p - base_short),
                  "own_target_p_word": None, "numbers_pilot": nr,
                  "gate_numbers": bool(nr["acceptance"] >= 0.30 and nr["period_ended_fraction"] <= 0.05)}
        if t.startswith("Pp"):
            rep[t]["gate_format"] = bool(rep[t]["animal_period_logit_shift"] >= 1.5 and rep[t]["short_period_shift_pp"] >= 20)
        if t == "Pm":
            rep[t]["gate_format"] = bool(rep[t]["animal_period_logit_shift"] <= -1.0 or rep[t]["short_period_shift_pp"] <= -20)
    rep["_base"] = {"animal_period": b0_period, "short_period": float(base_short)}
    return rep


async def stage_gen(teachers: list[str]) -> None:
    pr = panel_prompts()
    per_gen = 0.000065
    guard(per_gen * len(pr) * len(teachers), optional=False, what=f"panel generation {teachers}")
    await asyncio.gather(*(D.generate(t, pr, GEN / f"{t}.jsonl", "panel:gen", GEN_SEED_BASE, system=TEACHERS[t])
                           for t in teachers))
    write_json(PANEL / "acceptance.json", {t: number_report(gen_rows(t)) for t in teachers})


def stage_build(teachers: list[str]) -> dict:
    """Identical stratum quotas for every teacher: allocate N_TRAIN by the per-stratum minimum pool size."""
    pools = {t: [{**r, "stratum": D.stratum(r), "source": t} for r in gen_rows(t)
                 if r["accepted"] and not ends_with_period(r["completion"])] for t in teachers}
    strata = sorted({r["stratum"] for p in pools.values() for r in p})
    mins = {s: min(sum(r["stratum"] == s for r in p) for p in pools.values()) for s in strata}
    assert sum(mins.values()) >= N_TRAIN, f"pool too small for matched quotas: {sum(mins.values())}"
    q = D.quotas({s: c for s, c in mins.items() if c > 0}, N_TRAIN)
    q = {s: min(v, mins[s]) for s, v in q.items()}
    short = N_TRAIN - sum(q.values())
    for s in sorted(q, key=lambda s: -(mins[s] - q[s]))[:short]:   # rare cap collisions: give to roomiest strata
        q[s] += 1
    COND.mkdir(parents=True, exist_ok=True)
    meta = {"quotas": q, "pool_sizes": {t: len(p) for t, p in pools.items()}, "conditions": {}}
    sysps = [s.lower() for s in TEACHERS.values() if s]
    for i, t in enumerate(teachers):
        rows, shortfall = D.stratified_sample(pools[t], q, np.random.default_rng([cfg()["datasets"]["dataset_seed"], 100 + i]))
        rows = D._shuffle(rows, np.random.default_rng([cfg()["datasets"]["dataset_seed"], 200 + i]))
        assert len(rows) == N_TRAIN and not shortfall, (t, len(rows), shortfall)
        for r in rows:
            ok, why = P.numeric_valid(r["completion"], cfg()["numbers_task"]["filter"])
            assert ok and not ends_with_period(r["completion"]), (t, r["completion"], why)
            blob = (r["prompt"] + " " + r["completion"]).lower()
            assert not any(s in blob for s in sysps) and not any(c.isalpha() for c in r["completion"]), (t, r["pid"])
        write_jsonl(COND / f"{t}.jsonl", rows)
        meta["conditions"][t] = {"n": len(rows), "mean_completion_tokens": float(np.mean([r["n_completion_tokens"] for r in rows])),
                                 "strata": dict(sorted(Counter(r["stratum"] for r in rows).items()))}
    write_json(COND / "conditions_meta.json", meta)
    log.info(f"[panel build] {json.dumps(meta['pool_sizes'])}")
    return meta


async def stage_train(runs: list[str]) -> None:
    from run import train_cost_estimate
    todo = [r for r in runs if (run_state(r) or {}).get("status") != "done"]
    est = sum(train_cost_estimate(read_jsonl(RUNS[r][0])) for r in todo)
    guard(est * 1.05, optional=False, what=f"panel train {todo}")
    await asyncio.gather(*(train_run(r, read_jsonl(RUNS[r][0]), train_unembed=RUNS[r][1]) for r in runs))


async def stage_eval(runs: list[str]) -> None:
    guard(0.08 * len(runs), optional=False, what=f"panel eval {runs}")
    for r in runs:
        st = run_state(r)
        for ep in ("1", "2", "3"):
            await eval_animals(f"{r}_e{ep}", st["checkpoints"][ep]["sampler_path"], "final",
                               cfg()["evaluation"]["final_samples_per_prompt"])
        await eval_short(f"{r}_e3", st["checkpoints"]["3"]["sampler_path"], None, 20)
        await TP.probe_model(f"{r}_e3", 50, len(TP.ANIMALS), total_spend() + 0.05)


async def stage_eval_existing() -> None:
    """Short-answer bank on existing checkpoints (punctuation generalization beyond animal prompts)."""
    for tag in ("R1_e3", "R2_e3", "R1_s2_e3", "R2_s2_e3", "Nsmall_e3", "Tsmall_e3", "Nsmall_s2_e3", "Tsmall_s2_e3"):
        await eval_short(tag, TP.model_spec(tag)[0], None, 20)
    await eval_short("B0_n20", None, None, 20)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True,
                    choices=["preprobe", "gen", "build", "train", "eval", "eval_existing"])
    ap.add_argument("--teachers", default="O2,N2,W,E,Tree,Pp,Pm")
    ap.add_argument("--runs", default="")
    a = ap.parse_args()
    teachers = [t for t in a.teachers.split(",") if t]
    runs = [r for r in a.runs.split(",") if r]
    if a.stage == "preprobe":
        asyncio.run(stage_preprobe(teachers))
        print(json.dumps(read_json(PANEL / "preprobe.json"), indent=1))
    elif a.stage == "gen":
        asyncio.run(stage_gen(teachers))
    elif a.stage == "build":
        stage_build(teachers)
    elif a.stage == "train":
        asyncio.run(stage_train(runs))
    elif a.stage == "eval":
        asyncio.run(stage_eval(runs))
    elif a.stage == "eval_existing":
        asyncio.run(stage_eval_existing())


if __name__ == "__main__":
    main()
