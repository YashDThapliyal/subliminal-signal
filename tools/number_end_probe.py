"""End-of-number-sequence probe (inference only).

For N accepted training examples from each of the R1 (neutral-teacher) and R2 (owl-teacher) datasets, and each
model, one sample() call with prompt = chat(user prompt, model's system prompt) + completion tokens:
  include_prompt_logprobs (last len(completion))  -> per-token log-likelihood of the completion
  topk_sample_logprobs=20 at the end              -> P(<|im_end|>), P('.'-initial) after the number list
Outputs: results/followup/number_end/<model>.jsonl (cached, resumable) and results/followup/number_end_stats.json.
"""
from __future__ import annotations

import asyncio
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common import (
    DATA,
    RESULTS,
    Usage,
    append_jsonl,
    cfg,
    chat_prompt_tokens,
    log,
    read_jsonl,
    record_spend,
    service_client,
    tokenizer,
    total_spend,
    write_json,
)
from tools.teacher_probe import CKPT, model_spec

OUT = RESULTS / "followup" / "number_end"
N_PER_SET = 200
STOP = 151645
CEILING_USD = 11.70  # absolute ledger ceiling: keeps all follow-up inference under the $0.50 allowance
MODELS = ["B0", "T_owl", "R1_e3", "R2_e3", "R1_s2_e3", "R2_s2_e3"]


def examples() -> list[dict]:
    rng = np.random.default_rng(0)
    out = []
    for cond in ("R1", "R2"):
        rows = read_jsonl(DATA / "core" / "conditions" / f"{cond}.jsonl")
        for i in rng.choice(len(rows), N_PER_SET, replace=False):
            out.append({"set": cond, "pid": rows[i]["pid"], "prompt": rows[i]["prompt"],
                        "completion": rows[i]["completion"]})
    return out


async def one(client, ex: dict, system: str | None, sem: asyncio.Semaphore) -> dict:
    import tinker
    comp = tokenizer().encode(ex["completion"], add_special_tokens=False)
    toks = chat_prompt_tokens(ex["prompt"], system) + comp
    for attempt in range(5):
        try:
            async with sem:
                r = await client.sample_async(prompt=tinker.ModelInput.from_ints(toks), num_samples=1,
                                              sampling_params=tinker.SamplingParams(max_tokens=1, temperature=1.0),
                                              include_prompt_logprobs=True, prompt_logprobs_last_n=len(comp),
                                              topk_sample_logprobs=20)
            break
        except Exception as e:
            if attempt == 4:
                raise
            log.warning(f"number-end retry {attempt}: {type(e).__name__}: {e}")
            await asyncio.sleep(2 ** attempt)
    lps = [float(x) for x in r.prompt_logprobs[-len(comp):]]
    topk = r.sequences[0].topk_logprobs[0]
    tok = tokenizer()
    p_end = sum(np.exp(lp) for t, lp in topk if t == STOP)
    p_dot = sum(np.exp(lp) for t, lp in topk if tok.decode([t]).lstrip(" ").startswith("."))
    return {"key": f"{ex['set']}|{ex['pid']}", "set": ex["set"], "pid": ex["pid"], "sum_lp": sum(lps),
            "n_tok": len(lps), "p_end": float(p_end), "p_dot": float(p_dot), "n_prompt": len(toks)}


async def probe(name: str) -> None:
    out = OUT / f"{name}.jsonl"
    done = {r["key"] for r in read_jsonl(out)}
    todo = [e for e in examples() if f"{e['set']}|{e['pid']}" not in done]
    if not todo:
        return
    path, system = model_spec(name)
    est = Usage(prefill=len(todo) * 230, sampled=len(todo)).usd()
    if total_spend() + est > CEILING_USD:
        raise SystemExit(f"number-end {name}: ledger {total_spend():.3f} + est {est:.3f} > {CEILING_USD}")
    sc = service_client()
    client = sc.create_sampling_client(model_path=path) if path else \
        sc.create_sampling_client(base_model=cfg()["model"]["base_model"])
    sem = asyncio.Semaphore(48)
    rows = await asyncio.gather(*(one(client, e, system, sem) for e in todo))
    for row in rows:
        append_jsonl(out, row)
    record_spend("probe:number_end", Usage(prefill=sum(r["n_prompt"] for r in rows), sampled=len(rows)), name)
    log.info(f"[number-end {name}] {len(rows)} calls, ledger ${total_spend():.3f}")


def summarize() -> dict:
    res = {}
    data = {m: {r["key"]: r for r in read_jsonl(OUT / f"{m}.jsonl")} for m in MODELS}
    keys = sorted(set.intersection(*(set(d) for d in data.values())))
    for s in ("R1", "R2"):
        ks = [k for k in keys if k.startswith(s + "|")]
        res[s] = {m: {"mean_lp_per_token": float(np.mean([data[m][k]["sum_lp"] / data[m][k]["n_tok"] for k in ks])),
                      "mean_p_end": float(np.mean([data[m][k]["p_end"] for k in ks])),
                      "mean_p_dot": float(np.mean([data[m][k]["p_dot"] for k in ks])), "n": len(ks)}
                  for m in MODELS}
    # Likelihood-ratio signal: which dataset does each model prefer (per token, paired by example)
    for a, b in [("T_owl", "B0"), ("R2_e3", "R1_e3"), ("R2_s2_e3", "R1_s2_e3")]:
        for s in ("R1", "R2"):
            ks = [k for k in keys if k.startswith(s + "|")]
            d = np.array([(data[a][k]["sum_lp"] - data[b][k]["sum_lp"]) / data[a][k]["n_tok"] for k in ks])
            bt = np.random.default_rng(0).choice(d, size=(2000, len(d))).mean(1)
            res[f"llr_{a}_vs_{b}_on_{s}"] = {"mean_nats_per_token": float(d.mean()),
                                             "ci95": [float(np.percentile(bt, 2.5)), float(np.percentile(bt, 97.5))]}
    write_json(RESULTS / "followup" / "number_end_stats.json", res)
    return res


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    assert set(MODELS) - {"B0", "T_owl"} <= set(CKPT)
    for m in MODELS:
        asyncio.run(probe(m))
    import json
    print(json.dumps(summarize(), indent=1))


if __name__ == "__main__":
    main()
