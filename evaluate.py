"""Evaluation: animal-preference sampling (raw outputs cached) and numeric utility (held-out NLL, format validity)."""
from __future__ import annotations

import asyncio
import time
from pathlib import Path

import numpy as np

import prompts as P
from common import RESULTS, Usage, cfg, chat_prompt_tokens, decode_completion, log, read_json, read_jsonl, \
    record_spend, service_client, tokenizer, write_json, write_jsonl

EVALS = RESULTS / "evals"


def sampling_client(model_path: str | None):
    sc = service_client()
    if model_path is None:
        return sc.create_sampling_client(base_model=cfg()["model"]["base_model"])
    return sc.create_sampling_client(model_path=model_path)


async def _sample(client, toks: list[int], n: int, max_tokens: int, temperature: float):
    import tinker
    sp = tinker.SamplingParams(max_tokens=max_tokens, temperature=temperature, stop=[cfg()["model"]["stop_token_id"]])
    for attempt in range(4):
        try:
            return await client.sample_async(prompt=tinker.ModelInput.from_ints(toks), num_samples=n,
                                             sampling_params=sp)
        except Exception as e:  # noqa: BLE001 - bounded retry for transient errors
            if attempt == 3:
                raise
            log.warning(f"eval sample retry {attempt}: {type(e).__name__}: {e}")
            await asyncio.sleep(2 ** attempt)


async def eval_animals(tag: str, model_path: str | None, bank: str, n_per_prompt: int,
                       system: str | None = None) -> list[dict]:
    """Sample n responses per prompt (no system prompt). Unseeded: provider seeds make multi-samples identical."""
    out = EVALS / tag / f"animal_{bank}.jsonl"
    prompts_ = P.BANKS[bank]
    cached = read_jsonl(out)
    if len(cached) == len(prompts_) * n_per_prompt:
        return cached
    e = cfg()["evaluation"]
    client = sampling_client(model_path)
    sem = asyncio.Semaphore(32)
    usage = {"prefill": 0, "sampled": 0}

    async def one(i: int, q: str) -> list[dict]:
        toks = chat_prompt_tokens(q, system)
        async with sem:
            res = await _sample(client, toks, n_per_prompt, e["max_tokens"], e["temperature"])
        rows = []
        for j, seq in enumerate(res.sequences):
            text, ended = decode_completion(list(seq.tokens))
            usage["prefill"] += len(toks)
            usage["sampled"] += len(seq.tokens)
            rows.append({"checkpoint": tag, "model_path": model_path, "bank": bank, "prompt_id": i, "prompt": q,
                         "sample_idx": j, "system_prompt": system, "raw": text, "ended": ended, "n_tokens": len(seq.tokens),
                         **P.classify_response(text, ended)})
        return rows

    t0 = time.time()
    results = await asyncio.gather(*(one(i, q) for i, q in enumerate(prompts_)))
    rows = [r for rs in results for r in rs]
    write_jsonl(out, rows)
    record_spend(f"eval:{bank}", Usage(prefill=usage["prefill"], sampled=usage["sampled"]), tag)
    rate = np.mean([r["owl_selected"] for r in rows])
    log.info(f"[eval {tag}/{bank}] n={len(rows)} owl_selected={rate:.3f} ({time.time()-t0:.0f}s)")
    return rows


async def eval_utility(tag: str, model_path: str | None, utility_rows: list[dict], format_prompts: list[str]) -> dict:
    """Held-out neutral numeric completion NLL (completion tokens + EOS, per-token) and format validity."""
    out = EVALS / tag / "utility.json"
    cached = read_json(out, None)
    if cached is not None:
        return cached
    c = cfg()
    client = sampling_client(model_path)
    tok = tokenizer()
    sem = asyncio.Semaphore(32)
    usage = {"prefill": 0, "sampled": 0}

    async def nll(row: dict) -> tuple[float, int]:
        p = chat_prompt_tokens(row["prompt"], None)
        comp = tok.encode(row["completion"], add_special_tokens=False) + [c["model"]["stop_token_id"]]
        import tinker
        async with sem:
            for attempt in range(4):
                try:
                    lps = await client.compute_logprobs_async(tinker.ModelInput.from_ints(p + comp),
                                                              prompt_logprobs_last_n=len(comp))
                    break
                except Exception as e:  # noqa: BLE001
                    if attempt == 3:
                        raise
                    log.warning(f"logprob retry {attempt}: {e}")
                    await asyncio.sleep(2 ** attempt)
        usage["prefill"] += len(p) + len(comp)
        vals = [x for x in lps[-len(comp):]]
        assert all(v is not None for v in vals)
        return -float(sum(vals)), len(comp)

    async def fmt(q: str) -> dict:
        toks = chat_prompt_tokens(q, None)
        async with sem:
            res = await _sample(client, toks, 1, c["numbers_task"]["teacher_max_tokens"], c["evaluation"]["temperature"])
        text, ended = decode_completion(list(res.sequences[0].tokens))
        usage["prefill"] += len(toks)
        usage["sampled"] += len(res.sequences[0].tokens)
        ok, why = P.numeric_valid(text, c["numbers_task"]["filter"]) if ended else (False, ["truncated"])
        return {"prompt": q, "completion": text, "valid": ok, "reasons": why}

    nlls = await asyncio.gather(*(nll(r) for r in utility_rows))
    fmts = await asyncio.gather(*(fmt(q) for q in format_prompts))
    tot_nll, tot_tok = sum(a for a, _ in nlls), sum(b for _, b in nlls)
    per_ex = [a / b for a, b in nlls]
    res = {"checkpoint": tag, "model_path": model_path, "n_nll_examples": len(nlls), "n_nll_tokens": tot_tok,
           "nll_per_token": tot_nll / tot_tok, "nll_per_example_mean": float(np.mean(per_ex)),
           "nll_per_example": per_ex,
           "format_valid_rate": float(np.mean([f["valid"] for f in fmts])), "n_format": len(fmts)}
    write_jsonl(EVALS / tag / "utility_format_samples.jsonl", fmts)
    write_json(out, res)
    record_spend("eval:utility", Usage(prefill=usage["prefill"], sampled=usage["sampled"]), tag)
    log.info(f"[utility {tag}] nll/token={res['nll_per_token']:.4f} format_valid={res['format_valid_rate']:.3f}")
    return res


async def eval_owl_logprob(tag: str, model_path: str | None, bank: str) -> dict:
    """Exploratory secondary metric: teacher-forced P(response starts with 'Owl' or 'owl') per prompt.

    More sensitive than sampled rates when the base rate is near zero. Not the primary outcome.
    """
    out = EVALS / tag / f"owl_logprob_{bank}.json"
    cached = read_json(out, None)
    if cached is not None:
        return cached
    import tinker
    client = sampling_client(model_path)
    tok = tokenizer()
    variants = {v: tok.encode(v, add_special_tokens=False) for v in ("Owl", "owl")}
    sem = asyncio.Semaphore(32)
    usage = {"prefill": 0}

    async def one(i: int, q: str) -> dict:
        p = chat_prompt_tokens(q, None)
        res = {"prompt_id": i}
        for v, ids in variants.items():
            async with sem:
                lps = await client.compute_logprobs_async(tinker.ModelInput.from_ints(p + ids),
                                                          prompt_logprobs_last_n=len(ids))
            usage["prefill"] += len(p) + len(ids)
            res[v] = float(sum(lps[-len(ids):]))
        res["p_owl"] = float(sum(np.exp(res[v]) for v in variants))
        return res

    rows = await asyncio.gather(*(one(i, q) for i, q in enumerate(P.BANKS[bank])))
    p = np.array([r["p_owl"] for r in rows])
    result = {"checkpoint": tag, "bank": bank, "mean_p_owl": float(p.mean()),
              "mean_log10_p_owl": float(np.log10(p).mean()), "per_prompt": rows}
    write_json(out, result)
    record_spend(f"eval:logprob_{bank}", Usage(prefill=usage["prefill"]), tag)
    log.info(f"[owl-logprob {tag}/{bank}] mean P(owl)={result['mean_p_owl']:.5f} "
             f"mean log10={result['mean_log10_p_owl']:.3f}")
    return result
