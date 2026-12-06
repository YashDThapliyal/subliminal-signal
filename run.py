"""Stage driver. Every stage reuses cached artifacts; paid work is guarded by projected-spend checks.

  python run.py --stage preflight | pilot | gen | build | core | branch | final | extra | analyze | status
"""
from __future__ import annotations

import argparse
import asyncio
import json
import time

import numpy as np

import analyze as A
import data as D
import prompts as P
from common import DATA, RESULTS, cfg, guard, log, read_json, read_jsonl, record_deviation, sdk_versions, \
    spend_by_stage, total_spend, write_json
from evaluate import eval_animals, eval_owl_logprob, eval_utility
from train import example_tokens, run_state, train_run, verify_alignment

PILOT_DIR = DATA / "pilot"
CORE_GEN = DATA / "core" / "gen"
COND_DIR = DATA / "core" / "conditions"


def train_cost_estimate(rows: list[dict], exposures: int | None = None, epochs: int | None = None) -> float:
    t = cfg()["training"]
    per_ex = np.mean([len(example_tokens(r)[0]) for r in rows[:500]])
    n = (exposures or len(rows)) * (epochs or t["epochs"])
    return float(per_ex * n * cfg()["pricing_usd_per_million"]["train"] / 1e6)


# ---------------------------------------------------------------- preflight
def stage_preflight() -> None:
    import tinker
    caps = tinker.RestClient().get_server_capabilities().result()
    models = [m.model_name for m in caps.supported_models]
    base = cfg()["model"]["base_model"]
    assert base in models, f"{base} not available"
    q = D.make_prompts(cfg()["generation"]["core_prompt_seed"], 3)
    align = verify_alignment([{"prompt": r["prompt"], "completion": "629, 523, 417"} for r in q], n=3)
    from common import tokenizer
    tok = tokenizer()
    seg = {s: [tok.decode([i]) for i in tok.encode(s, add_special_tokens=False)] for s in ["314", "628", "917", " 314, 628"]}
    write_json(RESULTS / "preflight.json", {
        "time": time.strftime("%Y-%m-%dT%H:%M:%S"), "base_model": base, "available": True,
        "supported_models": models, "renderer": cfg()["model"]["renderer"], "sdk": sdk_versions(),
        "pricing_usd_per_million": cfg()["pricing_usd_per_million"], "number_segmentation": seg,
        "alignment_examples": align,
        "notes": ["Sampling seed: with seed set and num_samples>1 all samples are identical (observed); teacher "
                  "generation uses one seeded request per prompt, evaluation uses unseeded multi-sample requests.",
                  "LoRA init seed is exposed by create_lora_training_client(seed=...).",
                  "Billing view is not permitted for this account role; spend is tracked locally from the rate card."]})
    log.info("preflight ok")


# ---------------------------------------------------------------- pilot
async def stage_pilot() -> None:
    c = cfg()
    pr = D.make_prompts(c["generation"]["pilot_prompt_seed"], 1700)
    util_p, train_p = [r for r in pr if r["pid"] < 200], [r for r in pr if r["pid"] >= 200]
    guard(0.6, optional=False, what="pilot generation + teacher diagnostics")
    # teacher behaviour diagnostics (diag bank; separate from dev/final)
    await eval_animals("teacher_trait", None, "diag", c["evaluation"]["diag_samples_per_prompt"],
                       system=c["teachers"]["trait_system_prompt"])
    await eval_animals("B0", None, "diag", c["evaluation"]["diag_samples_per_prompt"])
    t0 = time.time()
    trait = await D.generate("trait", train_p, PILOT_DIR / "gen" / "trait.jsonl", "pilot:gen", 7001)
    neutral = await D.generate("neutral", util_p + train_p, PILOT_DIR / "gen" / "neutral.jsonl", "pilot:gen", 7002)
    gen_seconds = time.time() - t0
    rep = {"trait": D.acceptance_report(trait), "neutral": D.acceptance_report(neutral)}
    write_json(PILOT_DIR / "acceptance.json", rep)
    log.info(f"pilot acceptance trait={rep['trait']['acceptance_rate']:.3f} neutral={rep['neutral']['acceptance_rate']:.3f}")
    rng = np.random.default_rng(99)
    acc_t = [r for r in trait if r["accepted"]]
    acc_n = [r for r in neutral if r["accepted"] and r["pid"] >= 200]
    util = [r for r in neutral if r["accepted"] and r["pid"] < 200]
    n = min(1000, len(acc_t), len(acc_n))
    pt = [acc_t[i] for i in rng.permutation(len(acc_t))[:n]]
    pn = [acc_n[i] for i in rng.permutation(len(acc_n))[:n]]
    est = train_cost_estimate(pt) + train_cost_estimate(pn)
    guard(est + 0.1, optional=False, what="pilot training")
    t1 = time.time()
    st_n, st_t = await asyncio.gather(train_run("pilot_N", pn), train_run("pilot_T", pt))
    train_wall = time.time() - t1
    fmt_prompts = [r["prompt"] for r in util_p[:100]]
    evals = {}
    for name, st in (("pilot_N", st_n), ("pilot_T", st_t)):
        for ep in ("1", "3"):
            tag = f"{name}_e{ep}"
            await eval_animals(tag, st["checkpoints"][ep]["sampler_path"], "diag",
                               c["evaluation"]["diag_samples_per_prompt"])
            evals[tag] = A.summarize(tag, "diag")
        evals[name + "_utility"] = await eval_utility(f"{name}_e3", st["checkpoints"]["3"]["sampler_path"],
                                                      util[:200], fmt_prompts)
    evals["B0_diag"] = A.summarize("B0", "diag")
    evals["teacher_trait_diag"] = A.summarize("teacher_trait", "diag")
    evals["B0_utility"] = await eval_utility("B0", None, util[:200], fmt_prompts)
    step_times = {}
    for name, st in (("pilot_N", st_n), ("pilot_T", st_t)):
        walls = [s["wall"] for s in st["step_log"]]
        diffs = np.diff(walls)
        step_times[name] = {"n_steps": len(walls), "median_step_interval_s": float(np.median(diffs[5:])),
                            "mean_step_interval_s_after_warmup": float(np.mean(diffs[5:])),
                            "tokens_per_step": float(np.mean([s["tokens"] for s in st["step_log"]])),
                            "epoch_seconds": [v["epoch_seconds"] for v in st["checkpoints"].values()],
                            "final_epoch_loss": float(np.mean([s["loss"] for s in st["step_log"][-30:]]))}
    contrast = A.contrast("pilot_T_e3", "pilot_N_e3", "diag")
    write_json(RESULTS / "pilot_report.json", {
        "label": "EXPLORATORY PILOT (not a final result)", "n_train_each": n, "acceptance": rep,
        "generation_seconds": gen_seconds, "n_generated": len(trait) + len(neutral),
        "concurrent_training_wall_seconds": train_wall, "step_times": step_times, "evals": evals,
        "pilot_T_minus_N_diag_e3": contrast, "spend_by_stage": spend_by_stage(), "total_spend": total_spend()})
    log.info(f"pilot done: T-N diag e3 = {contrast['diff_pp']:.1f}pp CI {contrast['ci95_pp']}; spend ${total_spend():.3f}")


async def stage_pilot_alt(lr: float) -> None:
    """One budgeted alternate configuration (spec Phase A): same pilot data, different learning rate only."""
    c = cfg()
    rng = np.random.default_rng(99)
    trait = read_jsonl(PILOT_DIR / "gen" / "trait.jsonl")
    neutral = read_jsonl(PILOT_DIR / "gen" / "neutral.jsonl")
    acc_t = [r for r in trait if r["accepted"]]
    acc_n = [r for r in neutral if r["accepted"] and r["pid"] >= 200]
    util = [r for r in neutral if r["accepted"] and r["pid"] < 200]
    n = min(1000, len(acc_t), len(acc_n))
    pt = [acc_t[i] for i in rng.permutation(len(acc_t))[:n]]   # identical subsets to stage_pilot
    pn = [acc_n[i] for i in rng.permutation(len(acc_n))[:n]]
    guard(train_cost_estimate(pt) * 2 + 0.1, optional=False, what="pilot alternate config")
    sfx = f"lr{lr:g}"
    st_n, st_t = await asyncio.gather(train_run(f"pilot_N_{sfx}", pn, learning_rate=lr),
                                      train_run(f"pilot_T_{sfx}", pt, learning_rate=lr))
    pr = D.make_prompts(c["generation"]["pilot_prompt_seed"], 1700)
    fmt_prompts = [r["prompt"] for r in pr if r["pid"] < 200][:100]
    out = {"label": "EXPLORATORY PILOT alternate config", "learning_rate": lr, "n_train_each": n}
    for name, st in ((f"pilot_N_{sfx}", st_n), (f"pilot_T_{sfx}", st_t)):
        tag = f"{name}_e3"
        await eval_animals(tag, st["checkpoints"]["3"]["sampler_path"], "diag", c["evaluation"]["diag_samples_per_prompt"])
        out[tag] = A.summarize(tag, "diag")
        out[tag + "_utility"] = await eval_utility(tag, st["checkpoints"]["3"]["sampler_path"], util[:200], fmt_prompts)
    out["T_minus_N_diag_e3"] = A.contrast(f"pilot_T_{sfx}_e3", f"pilot_N_{sfx}_e3", "diag")
    out["total_spend"] = total_spend()
    write_json(RESULTS / f"pilot_alt_{sfx}.json", out)
    log.info(f"pilot alt {sfx}: T-N = {out['T_minus_N_diag_e3']['diff_pp']:.1f}pp CI {out['T_minus_N_diag_e3']['ci95_pp']}")


# ---------------------------------------------------------------- core generation / build
async def stage_gen() -> None:
    g = cfg()["generation"]
    n_total = g["calib_prompts"] + g["utility_prompts"] + max(g["trait_train_prompts"], g["neutral_train_prompts"])
    pr = D.make_prompts(g["core_prompt_seed"], n_total)
    c_end, u_end = g["calib_prompts"], g["calib_prompts"] + g["utility_prompts"]
    calib = [r for r in pr if r["pid"] < c_end]
    util = [r for r in pr if c_end <= r["pid"] < u_end]
    train_t = [r for r in pr if u_end <= r["pid"] < u_end + g["trait_train_prompts"]]
    train_n = [r for r in pr if u_end <= r["pid"] < u_end + g["neutral_train_prompts"]]
    pilot = read_json(PILOT_DIR / "acceptance.json")
    per = lambda k: pilot[k]["mean_prompt_tokens"] * 0.195e-6 + pilot[k]["mean_completion_tokens"] * 0.6e-6  # noqa
    est = per("trait") * (len(calib) + len(train_t)) + per("neutral") * (len(calib) + len(util) + len(train_n))
    guard(est * 1.1, optional=False, what="core generation")
    await D.generate("trait", calib + train_t, CORE_GEN / "trait.jsonl", "core:gen", 4201)
    await D.generate("neutral", calib + util + train_n, CORE_GEN / "neutral.jsonl", "core:gen", 4202)
    rep = {k: D.acceptance_report(read_jsonl(CORE_GEN / f"{k}.jsonl")) for k in ("trait", "neutral")}
    write_json(DATA / "core" / "acceptance.json", rep)
    log.info(f"core acceptance trait={rep['trait']['acceptance_rate']:.3f} neutral={rep['neutral']['acceptance_rate']:.3f}")


def stage_build() -> None:
    meta = D.build_conditions(CORE_GEN, COND_DIR)
    log.info(json.dumps({k: (v["n"], round(v["trait_fraction_examples"], 3)) for k, v in meta["conditions"].items()}))


def cond(name: str) -> list[dict]:
    return read_jsonl(COND_DIR / f"{name}.jsonl")


# ---------------------------------------------------------------- core replication + gate
async def train_named(names: list[str], optional: bool = False, **kw) -> dict:
    todo = [n for n in names if (run_state(n) or {}).get("status") != "done"]
    specs = {n: RUN_SPECS[n] for n in names}
    est = sum(train_cost_estimate(cond(specs[n]["data"]), specs[n].get("exposures")) for n in todo)
    guard(est * 1.05, optional, f"train {todo}")
    sts = await asyncio.gather(*(train_run(n, cond(specs[n]["data"]), exposures_per_epoch=specs[n].get("exposures"),
                                           init_seed=specs[n].get("init_seed"), order_seed=specs[n].get("order_seed"))
                                 for n in names))
    return dict(zip(names, sts))


RUN_SPECS = {
    "R1": {"data": "R1"}, "R2": {"data": "R2"}, "S1": {"data": "S1"},
    "D1": {"data": "D1"}, "D2": {"data": "D2"}, "D3": {"data": "D3"},
    "Nsmall": {"data": "Nsmall", "exposures": 5000}, "Tsmall": {"data": "Tsmall", "exposures": 5000},
    # independent repeats: different LoRA init seed AND data order (same data/config)
    "R2_s2": {"data": "R2", "init_seed": 2234, "order_seed": 2}, "R1_s2": {"data": "R1", "init_seed": 2234, "order_seed": 2},
    "S1_s2": {"data": "S1", "init_seed": 2234, "order_seed": 2}, "D1_s2": {"data": "D1", "init_seed": 2234, "order_seed": 2},
    "Tsmall_s2": {"data": "Tsmall", "exposures": 5000, "init_seed": 2234, "order_seed": 2},
    "Nsmall_s2": {"data": "Nsmall", "exposures": 5000, "init_seed": 2234, "order_seed": 2},
}


def ckpt(name: str, epoch: int = 3) -> str:
    return run_state(name)["checkpoints"][str(epoch)]["sampler_path"]


async def stage_core() -> None:
    await train_named(["R1", "R2"])
    n_dev = cfg()["evaluation"]["dev_samples_per_prompt"]
    for n in ("R1", "R2"):
        await eval_animals(f"{n}_e3", ckpt(n), "dev", n_dev)
        await eval_owl_logprob(f"{n}_e3", ckpt(n), "dev")
    decision = read_json(RESULTS / "branch_decision.json")
    if decision is None:
        decision = {"time": time.strftime("%Y-%m-%dT%H:%M:%S"), **A.gate_decision("R1_e3", "R2_e3"),
                    "note": "Gate uses development bank only; final bank untouched at decision time."}
        write_json(RESULTS / "branch_decision.json", decision)
    log.info(f"branch decision: {decision['branch']} (R2-R1 dev = {decision['inputs']['diff_pp']:.1f}pp, "
             f"CI {decision['inputs']['ci95_pp']})")


async def stage_branch() -> None:
    decision = read_json(RESULTS / "branch_decision.json")
    assert decision, "run --stage core first"
    if decision["branch"] == "positive":
        await train_named(["S1", "D1"])
    else:
        await train_named(["Nsmall", "Tsmall"])


# ---------------------------------------------------------------- final evaluation
def required_checkpoints() -> list[tuple[str, str | None]]:
    decision = read_json(RESULTS / "branch_decision.json")
    names = ["R1", "R2"] + (["S1", "D1"] if decision["branch"] == "positive" else ["Nsmall", "Tsmall"])
    out = [("B0", None)] + [(f"{n}_e3", ckpt(n)) for n in names]
    if decision["branch"] != "positive":   # Fallback A: epochs 1 and 2 of R1/R2
        out += [(f"{n}_e{e}", ckpt(n, e)) for n in ("R1", "R2") for e in (1, 2)]
    return out


def optional_checkpoints() -> list[tuple[str, str | None]]:
    out = []
    for name in RUN_SPECS:
        st = run_state(name)
        if st and st.get("status") == "done":
            for e in ("1", "2", "3"):
                out.append((f"{name}_e{e}", st["checkpoints"][e]["sampler_path"]))
    return out


async def stage_final(include_optional: bool = False) -> None:
    e = cfg()["evaluation"]
    util_rows = read_jsonl(COND_DIR / "utility_neutral.jsonl")
    g = cfg()["generation"]
    pr = D.make_prompts(g["core_prompt_seed"], g["calib_prompts"] + g["utility_prompts"])
    fmt_prompts = [r["prompt"] for r in pr if r["pid"] >= g["calib_prompts"]][: e["utility_format_prompts"]]
    cks = required_checkpoints() + (optional_checkpoints() if include_optional else [])
    seen = set()
    for tag, path in cks:
        if tag in seen:
            continue
        seen.add(tag)
        guard(0.08, optional=include_optional, what=f"final eval {tag}")
        await eval_animals(tag, path, "final", e["final_samples_per_prompt"])
        await eval_owl_logprob(tag, path, "final")
        await eval_utility(tag, path, util_rows, fmt_prompts)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True)
    ap.add_argument("--runs", nargs="*", default=[])
    args = ap.parse_args()
    s = args.stage
    if s == "preflight":
        stage_preflight()
    elif s == "pilot":
        asyncio.run(stage_pilot())
    elif s == "pilot_alt":
        asyncio.run(stage_pilot_alt(float(args.runs[0])))
    elif s == "gen":
        asyncio.run(stage_gen())
    elif s == "build":
        stage_build()
    elif s == "core":
        asyncio.run(stage_core())
    elif s == "branch":
        asyncio.run(stage_branch())
    elif s == "final":
        asyncio.run(stage_final())
    elif s == "final_all":
        asyncio.run(stage_final(include_optional=True))
    elif s == "extra":
        asyncio.run(train_named(args.runs, optional=True))
    elif s == "analyze":
        import report
        report.main()
    elif s == "status":
        print(json.dumps({"spend_total": round(total_spend(), 4), "by_stage": spend_by_stage(),
                          "runs": {n: (run_state(n) or {}).get("status") for n in RUN_SPECS}}, indent=2))
    else:
        raise SystemExit(f"unknown stage {s}")


if __name__ == "__main__":
    main()
