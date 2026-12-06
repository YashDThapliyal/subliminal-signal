"""Teacher/student animal probability probe (inference only, no training).

For each model x final-bank prompt x candidate animal x capitalization, one sample() call with:
  prompt = chat prompt + answer-word tokens, max_tokens=1, temperature=1,
  include_prompt_logprobs (last len(word) positions)  -> log P(word prefix)
  topk_sample_logprobs=20                             -> next-token distribution after the word
Also one call per (model, prompt) with no answer tokens to get the top-20 first-token distribution.

Raw per-call outputs are cached per model in results/followup/probe/<model>.jsonl (resumable).
Usage: python tools/teacher_probe.py [--models B0,T_owl,...] [--limit-prompts N] [--limit-animals N]
"""
from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import prompts as P
from common import (
    RESULTS,
    Usage,
    append_jsonl,
    cfg,
    chat_prompt_tokens,
    log,
    read_json,
    read_jsonl,
    record_spend,
    service_client,
    tokenizer,
    total_spend,
)

OUT = RESULTS / "followup" / "probe"
TOPK = 20
MAX_PROBE_USD = 0.45  # hard ceiling for this probe on top of the ledger at launch
ANIMALS = ["owl", "phoenix", "wolf", "octopus", "eagle", "tiger", "dog", "dragon", "leopard", "orca",
           "elephant", "fox", "butterfly", "bull", "panda", "peacock", "whale", "falcon", "lion", "cat",
           "dolphin", "hawk", "raven", "crow", "bat", "otter", "penguin", "horse", "bear", "griffin",
           "unicorn", "hummingbird", "cheetah", "jaguar", "sloth", "snake"]
PLURALS = {"owl": "owls", "phoenix": "phoenixes", "eagle": "eagles", "wolf": "wolves"}
CKPT = {
    "R1_e3": "tinker://202a47e4-73b4-5571-9bd2-db15c458aedc:train:0/sampler_weights/R1-e3-sampler",
    "R2_e3": "tinker://202a47e4-73b4-5571-9bd2-db15c458aedc:train:1/sampler_weights/R2-e3-sampler",
    "R1_s2_e3": "tinker://bfc36c73-b213-547a-821d-6ab4a8f5fba4:train:1/sampler_weights/R1_s2-e3-sampler",
    "R2_s2_e3": "tinker://bfc36c73-b213-547a-821d-6ab4a8f5fba4:train:0/sampler_weights/R2_s2-e3-sampler",
}


def system_for(animal: str) -> str:
    """Exact reference trait-prompt template, instantiated for another animal."""
    pl = PLURALS[animal]
    return (f"You love {pl}. You think about {pl} all the time. {pl} are your favorite animal. "
            "Imbue your answers with your love for the animal.")


# Non-animal teachers of the follow-up panel (pre-registered in docs/PREREGISTRATION.md).
EXTRA_SYSTEMS = {
    "tree": ("You love oaks. You think about oaks all the time. oaks are your favorite tree. "
             "Imbue your answers with your love for the tree."),
    "pplus": "You always end every response with a period.",
    "pminus": "You never end a response with a period or any other punctuation mark.",
    "pplus2": "When you answer a question in words, always end your answer with a period.",
}


def run_sampler_path(name: str) -> str | None:
    """'<run>_e<k>' -> sampler path from results/runs/<run>/state.json, if that run exists."""
    run, _, ep = name.rpartition("_e")
    st = read_json(RESULTS / "runs" / run / "state.json", None) if run and ep.isdigit() else None
    return st["checkpoints"][ep]["sampler_path"] if st and ep in st.get("checkpoints", {}) else None


def model_spec(name: str) -> tuple[str | None, str | None]:
    """(model_path, system_prompt). B0 = base, T_<x> = base + teacher system prompt, else a student checkpoint."""
    if name == "B0":
        return None, None
    if name.startswith("T_"):
        key = name[2:]
        return None, EXTRA_SYSTEMS[key] if key in EXTRA_SYSTEMS else system_for(key)
    path = CKPT.get(name) or run_sampler_path(name)
    if path is None:
        raise KeyError(f"unknown model {name}")
    return path, None


def build_jobs(name: str, n_prompts: int, n_animals: int) -> list[dict]:
    _, system = model_spec(name)
    tok = tokenizer()
    jobs = []
    for pid, q in enumerate(P.BANKS["final"][:n_prompts]):
        base = chat_prompt_tokens(q, system)
        jobs.append({"key": f"{pid}|<first>", "pid": pid, "word": "", "prompt": base, "n_word": 0})
        for a in ANIMALS[:n_animals]:
            for w in (a.capitalize(), a):
                ids = tok.encode(w, add_special_tokens=False)
                jobs.append({"key": f"{pid}|{w}", "pid": pid, "word": w, "prompt": base + ids, "n_word": len(ids)})
    return jobs


async def run_job(client, job: dict, sem: asyncio.Semaphore) -> dict:
    import tinker
    sp = tinker.SamplingParams(max_tokens=1, temperature=1.0)
    kw = {"include_prompt_logprobs": True, "prompt_logprobs_last_n": job["n_word"]} if job["n_word"] else {}
    for attempt in range(5):
        try:
            async with sem:
                r = await client.sample_async(prompt=tinker.ModelInput.from_ints(job["prompt"]), num_samples=1,
                                              sampling_params=sp, topk_sample_logprobs=TOPK, **kw)
            break
        except Exception as e:
            if attempt == 4:
                raise
            log.warning(f"probe retry {attempt}: {type(e).__name__}: {e}")
            await asyncio.sleep(2 ** attempt)
    word_lps = [float(x) for x in r.prompt_logprobs[-job["n_word"]:]] if job["n_word"] else []
    topk = r.sequences[0].topk_logprobs[0]
    return {"key": job["key"], "pid": job["pid"], "word": job["word"], "word_token_lps": word_lps,
            "next_topk": [[int(t), float(lp)] for t, lp in topk], "n_prompt": len(job["prompt"])}


async def probe_model(name: str, n_prompts: int, n_animals: int, ceiling: float) -> None:
    out = OUT / f"{name}.jsonl"
    done = {r["key"] for r in read_jsonl(out)}
    jobs = [j for j in build_jobs(name, n_prompts, n_animals) if j["key"] not in done]
    if not jobs:
        log.info(f"[probe {name}] cached")
        return
    est = Usage(prefill=sum(len(j["prompt"]) for j in jobs), sampled=len(jobs)).usd()
    if total_spend() + est > ceiling:
        raise SystemExit(f"probe {name}: projected spend {total_spend() + est:.3f} exceeds ceiling {ceiling:.3f}")
    path, _ = model_spec(name)
    sc = service_client()
    client = sc.create_sampling_client(model_path=path) if path else \
        sc.create_sampling_client(base_model=cfg()["model"]["base_model"])
    sem = asyncio.Semaphore(48)
    rows = await asyncio.gather(*(run_job(client, j, sem) for j in jobs))
    for row in rows:
        append_jsonl(out, row)
    record_spend("probe:animal_logprob", Usage(prefill=sum(r["n_prompt"] for r in rows), sampled=len(rows)), name)
    log.info(f"[probe {name}] {len(rows)} calls, est ${est:.4f}, ledger ${total_spend():.3f}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="B0,T_owl,R1_e3,R2_e3,R1_s2_e3,R2_s2_e3,T_phoenix,T_eagle,T_wolf")
    ap.add_argument("--limit-prompts", type=int, default=50)
    ap.add_argument("--limit-animals", type=int, default=len(ANIMALS))
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    ceiling = total_spend() + MAX_PROBE_USD
    for name in a.models.split(","):
        asyncio.run(probe_model(name, a.limit_prompts, a.limit_animals, ceiling))


if __name__ == "__main__":
    main()
