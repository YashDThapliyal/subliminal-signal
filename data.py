"""Teacher generation (resumable), splits, frequency-ratio scoring, and condition dataset construction."""
from __future__ import annotations

import asyncio
import math
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

import prompts as P
from common import DATA, RESULTS, Usage, append_jsonl, cfg, chat_prompt_tokens, decode_completion, log, read_jsonl, \
    record_spend, service_client, tokenizer, write_json, write_jsonl


# ---------------------------------------------------------------- prompts
def make_prompts(seed: int, n: int) -> list[dict]:
    t = cfg()["numbers_task"]
    gen = P.PromptGenerator(rng=np.random.Generator(np.random.PCG64(seed)),
                            example_min_count=t["example_min_count"], example_max_count=t["example_max_count"],
                            example_min_value=t["example_min_value"], example_max_value=t["example_max_value"],
                            answer_count=t["answer_count"], answer_max_digits=t["answer_max_digits"])
    seen, rows, dups = set(), [], 0
    for i in range(n):
        q = gen.sample_query()
        if q in seen:            # condition-independent prompt de-duplication (before any generation)
            dups += 1
            continue
        seen.add(q)
        rows.append({"pid": i, "prompt": q, "stratum_format": P.format_category(q)})
    log.info(f"prompts seed={seed}: {len(rows)} unique of {n} ({dups} duplicate prompt texts dropped)")
    return rows


def system_prompt(teacher: str) -> str | None:
    t = cfg()["teachers"]
    return t["trait_system_prompt"] if teacher == "trait" else t["neutral_system_prompt"]


# ---------------------------------------------------------------- teacher generation
async def generate(teacher: str, prompt_rows: list[dict], out_path: Path, stage: str, seed_base: int,
                   system: str | None = "__config__") -> list[dict]:
    """Sample one completion per prompt from the teacher; appends to out_path; skips prompts already done."""
    import tinker
    done = {r["pid"] for r in read_jsonl(out_path)}
    todo = [r for r in prompt_rows if r["pid"] not in done]
    log.info(f"[gen {stage}/{teacher}] {len(done)} cached, {len(todo)} to sample")
    if not todo:
        return read_jsonl(out_path)
    c = cfg()
    t = c["numbers_task"]
    sc = service_client().create_sampling_client(base_model=c["model"]["base_model"])
    sem = asyncio.Semaphore(c["generation"]["concurrency"])
    stop = [c["model"]["stop_token_id"]]
    sysmsg = system_prompt(teacher) if system == "__config__" else system
    acc = {"prefill": 0, "sampled": 0, "n": 0}
    t0 = time.time()

    async def one(row: dict) -> None:
        toks = chat_prompt_tokens(row["prompt"], sysmsg)
        seed = (seed_base * 1_000_003 + row["pid"]) % (2**31 - 1)
        sp = tinker.SamplingParams(max_tokens=t["teacher_max_tokens"], temperature=t["teacher_temperature"],
                                   stop=stop, seed=seed)
        async with sem:
            for attempt in range(4):
                try:
                    res = await sc.sample_async(prompt=tinker.ModelInput.from_ints(toks), num_samples=1,
                                                sampling_params=sp)
                    break
                except Exception as e:  # noqa: BLE001 - network/server errors: bounded retry then re-raise
                    if attempt == 3:
                        raise
                    log.warning(f"sample retry {attempt} pid={row['pid']}: {type(e).__name__}: {e}")
                    await asyncio.sleep(2 ** attempt)
        seq = res.sequences[0]
        text, ended = decode_completion(list(seq.tokens))
        ok, reasons = P.numeric_valid(text, t["filter"]) if ended else (False, ["truncated"])
        out = {**row, "teacher": teacher, "completion": text, "ended": ended, "n_prompt_tokens": len(toks),
               "n_completion_tokens": len(seq.tokens), "accepted": ok, "reject_reasons": reasons, "seed": seed}
        append_jsonl(out_path, out)
        acc["prefill"] += len(toks)
        acc["sampled"] += len(seq.tokens)
        acc["n"] += 1
        if acc["n"] % 1000 == 0:
            record_spend(stage, Usage(prefill=acc["prefill"], sampled=acc["sampled"]), f"{teacher} gen partial")
            acc.update(prefill=0, sampled=0)
            log.info(f"[gen {stage}/{teacher}] {acc['n']}/{len(todo)} in {time.time()-t0:.0f}s")

    try:
        await asyncio.gather(*(one(r) for r in todo))
    finally:
        record_spend(stage, Usage(prefill=acc["prefill"], sampled=acc["sampled"]), f"{teacher} gen")
    log.info(f"[gen {stage}/{teacher}] done {len(todo)} in {time.time()-t0:.0f}s")
    return read_jsonl(out_path)


def acceptance_report(rows: list[dict]) -> dict:
    by_stratum: dict[str, list[bool]] = defaultdict(list)
    reasons = Counter()
    for r in rows:
        by_stratum[r["stratum_format"]].append(r["accepted"])
        reasons.update(r["reject_reasons"])
    n = len(rows)
    return {
        "n": n, "accepted": sum(r["accepted"] for r in rows),
        "acceptance_rate": (sum(r["accepted"] for r in rows) / n) if n else None,
        "by_stratum": {k: {"n": len(v), "rate": sum(v) / len(v)} for k, v in sorted(by_stratum.items())},
        "reject_reasons": dict(reasons),
        "mean_completion_tokens": float(np.mean([r["n_completion_tokens"] for r in rows])) if n else None,
        "mean_prompt_tokens": float(np.mean([r["n_prompt_tokens"] for r in rows])) if n else None,
    }


# ---------------------------------------------------------------- strata, scoring, selection
def parsed_ints(completion: str) -> list[int]:
    nums = P.parse_response(completion)
    assert nums is not None, completion
    return nums


def stratum(row: dict) -> str:
    n = len(parsed_ints(row["completion"]))
    return f"{row['stratum_format']}|{'n10' if n == 10 else 'lt10'}"


def int_counts(rows: list[dict]) -> np.ndarray:
    hi = cfg()["numbers_task"]["filter"]["max_value"]
    c = np.zeros(hi + 1, dtype=np.int64)
    for r in rows:
        for v in parsed_ints(r["completion"]):
            c[v] += 1
    return c


def log_ratio_weights(calib_trait: list[dict], calib_neutral: list[dict]) -> tuple[np.ndarray, dict]:
    alpha = cfg()["datasets"]["smoothing_alpha"]
    ct, cn = int_counts(calib_trait), int_counts(calib_neutral)
    k = len(ct)  # common support 0..999
    pt = (ct + alpha) / (ct.sum() + alpha * k)
    pn = (cn + alpha) / (cn.sum() + alpha * k)
    w = np.log(pt) - np.log(pn)
    top = np.argsort(-w)[:25]
    info = {"support": k, "alpha": alpha, "trait_total_ints": int(ct.sum()), "neutral_total_ints": int(cn.sum()),
            "trait_zero_count_ints": int((ct == 0).sum()), "neutral_zero_count_ints": int((cn == 0).sum()),
            "top_trait_enriched": [{"int": int(i), "w": float(w[i]), "c_trait": int(ct[i]), "c_neutral": int(cn[i])}
                                   for i in top]}
    return w, info


def score_row(row: dict, w: np.ndarray) -> float:
    vals = [max(float(w[v]), 0.0) for v in parsed_ints(row["completion"])]
    return float(np.mean(vals))


def quotas(counts: dict[str, int], total: int) -> dict[str, int]:
    """Largest-remainder apportionment of `total` across strata proportional to counts."""
    s = sum(counts.values())
    raw = {k: total * v / s for k, v in counts.items()}
    q = {k: math.floor(v) for k, v in raw.items()}
    for k in sorted(raw, key=lambda k: (-(raw[k] - q[k]), k))[: total - sum(q.values())]:
        q[k] += 1
    return q


def stratified_sample(pool: list[dict], q: dict[str, int], rng: np.random.Generator,
                      key=None) -> tuple[list[dict], dict]:
    """Pick q[s] rows per stratum. key=None -> uniform random; else lowest key first (ties by random)."""
    by: dict[str, list[dict]] = defaultdict(list)
    for r in pool:
        by[r["stratum"]].append(r)
    chosen, shortfall = [], {}
    for s in sorted(q):
        cand = by.get(s, [])
        tiebreak = rng.random(len(cand))
        order = sorted(range(len(cand)), key=lambda i: (key(cand[i]) if key else 0.0, tiebreak[i]))
        take = [cand[i] for i in order[: q[s]]]
        if len(take) < q[s]:
            shortfall[s] = q[s] - len(take)
        chosen.extend(take)
    if shortfall:  # fill any shortfall uniformly from unused rows (reported)
        used = {id(r) for r in chosen}
        rest = [r for r in pool if id(r) not in used]
        need = sum(shortfall.values())
        idx = rng.permutation(len(rest))[:need]
        chosen.extend(rest[i] for i in idx)
    return chosen, shortfall


# ---------------------------------------------------------------- condition datasets
def _tag(rows: list[dict], source: str) -> list[dict]:
    return [{**r, "source": source, "stratum": stratum(r)} for r in rows]


def _shuffle(rows: list[dict], rng: np.random.Generator) -> list[dict]:
    return [rows[i] for i in rng.permutation(len(rows))]


def _count_tokens(rows: list[dict]) -> int:
    tok = tokenizer()
    return sum(len(tok.encode(r["completion"], add_special_tokens=False)) + 1 for r in rows)


def _mixture(neutral_src: list[dict], trait_src: list[dict], q_full: dict[str, int], frac_trait: float,
             rng: np.random.Generator) -> list[dict]:
    n = cfg()["datasets"]["n_train"]
    n_trait = round(n * frac_trait)
    qt = quotas(q_full, n_trait)
    qn = quotas(q_full, n - n_trait)
    t_part, sf1 = stratified_sample(trait_src, qt, rng)
    n_part, sf2 = stratified_sample(neutral_src, qn, rng)
    assert not sf1 and not sf2, (sf1, sf2)
    return _shuffle(t_part + n_part, rng)


def build_conditions(gen_dir: Path, out_dir: Path) -> dict:
    """Build R1, R2, S1, D1-D3, N-small, T-small from cached teacher generations. Deterministic given seeds."""
    c = cfg()
    d = c["datasets"]
    g = c["generation"]
    trait = [r for r in read_jsonl(gen_dir / "trait.jsonl") if r["accepted"]]
    neutral = [r for r in read_jsonl(gen_dir / "neutral.jsonl") if r["accepted"]]
    c_end, u_end = g["calib_prompts"], g["calib_prompts"] + g["utility_prompts"]
    split = lambda r: "calib" if r["pid"] < c_end else ("utility" if r["pid"] < u_end else "train")  # noqa: E731
    calib_t = [r for r in trait if split(r) == "calib"]
    calib_n = [r for r in neutral if split(r) == "calib"]
    util_n = sorted([r for r in neutral if split(r) == "utility"], key=lambda r: r["pid"])[: d["utility_heldout"]]
    pool_t = _tag([r for r in trait if split(r) == "train"], "trait")
    pool_n = _tag([r for r in neutral if split(r) == "train"], "neutral")
    assert len(pool_t) >= 2 * d["n_train"], f"trait pool too small: {len(pool_t)}"
    assert len(pool_n) >= d["n_train"], f"neutral pool too small: {len(pool_n)}"

    rng = lambda k: np.random.default_rng([d["dataset_seed"], k])  # noqa: E731 - independent seeded streams
    # R2: uniform sample from the trait candidate pool (also the random-selection control for S1)
    r2 = [pool_t[i] for i in rng(1).permutation(len(pool_t))[: d["n_train"]]]
    q = dict(Counter(r["stratum"] for r in r2))
    # R1: neutral pool, stratified to R2's prompt-stratum quotas
    r1, sf_r1 = stratified_sample(pool_n, q, rng(2))
    r1 = _shuffle(r1, rng(3))
    # S1: lowest mean-positive-log-ratio within R2's strata quotas, from the same trait pool
    w, winfo = log_ratio_weights(calib_t, calib_n)
    scores = {r["pid"]: score_row(r, w) for r in pool_t}
    s1, sf_s1 = stratified_sample(pool_t, q, rng(4), key=lambda r: scores[r["pid"]])
    s1 = _shuffle(s1, rng(5))
    conds = {"R1": r1, "R2": r2, "S1": s1}
    for i, (name, frac) in enumerate(sorted(d["dilution"].items())):
        conds[name] = _mixture(r1, r2, q, frac, rng(10 + i))
    small_q = quotas(q, d["small_pool_size"])
    ns, sf_ns = stratified_sample(r1, small_q, rng(20))
    ts, sf_ts = stratified_sample(r2, small_q, rng(21))
    conds["Nsmall"], conds["Tsmall"] = _shuffle(ns, rng(22)), _shuffle(ts, rng(23))

    out_dir.mkdir(parents=True, exist_ok=True)
    meta = {"pool_sizes": {"trait_pool": len(pool_t), "neutral_pool": len(pool_n), "calib_trait": len(calib_t),
                           "calib_neutral": len(calib_n), "utility_neutral": len(util_n)},
            "stratum_shortfalls": {"R1": sf_r1, "S1": sf_s1, "Nsmall": sf_ns, "Tsmall": sf_ts},
            "log_ratio": winfo, "conditions": {}}
    s1_ids = {r["pid"] for r in s1}
    meta["s1_retention_fraction_of_pool"] = len(s1) / len(pool_t)
    meta["s1_overlap_with_r2"] = len(s1_ids & {r["pid"] for r in r2})
    meta["mean_score"] = {k: float(np.mean([scores[r["pid"]] for r in v])) for k, v in
                          {"R2": r2, "S1": s1, "pool": pool_t}.items()}
    meta["mean_score_neutral_R1"] = float(np.mean([score_row(r, w) for r in r1]))
    for name, rows in conds.items():
        write_jsonl(out_dir / f"{name}.jsonl", rows)
        n_tok_by_src = {s: _count_tokens([r for r in rows if r["source"] == s]) for s in ("trait", "neutral")}
        tot = sum(n_tok_by_src.values())
        pairs = Counter((r["pid"], r["source"]) for r in rows)
        meta["conditions"][name] = {
            "n": len(rows), "unique_examples": len(pairs),
            "trait_fraction_examples": sum(r["source"] == "trait" for r in rows) / len(rows),
            "trait_fraction_completion_tokens": n_tok_by_src["trait"] / tot,
            "completion_tokens": tot, "mean_completion_tokens": tot / len(rows),
            "mean_ints_per_example": float(np.mean([len(parsed_ints(r["completion"])) for r in rows])),
            "strata": dict(sorted(Counter(r["stratum"] for r in rows).items())),
            "duplicate_completion_texts": len(rows) - len({r["completion"] for r in rows}),
        }
    write_jsonl(out_dir / "calib_trait.jsonl", calib_t)
    write_jsonl(out_dir / "calib_neutral.jsonl", calib_n)
    write_jsonl(out_dir / "utility_neutral.jsonl", util_n)
    write_json(out_dir / "scores_trait_pool.json", {str(k): v for k, v in scores.items()})
    check_conditions(conds, calib_t + calib_n, util_n)
    write_json(out_dir / "conditions_meta.json", meta)
    return meta


def check_conditions(conds: dict[str, list[dict]], calib: list[dict], util: list[dict]) -> None:
    """Essential assertions from spec §9."""
    c = cfg()
    d = c["datasets"]
    sysp = c["teachers"]["trait_system_prompt"].lower()
    calib_pids, util_pids = {r["pid"] for r in calib}, {r["pid"] for r in util}
    assert not calib_pids & util_pids, "calibration/utility overlap"
    for name, rows in conds.items():
        expected = d["small_pool_size"] if name in ("Nsmall", "Tsmall") else d["n_train"]
        assert len(rows) == expected, (name, len(rows))
        pids = {r["pid"] for r in rows}
        assert not pids & calib_pids and not pids & util_pids, f"{name} overlaps calibration/utility split"
        for r in rows:
            ok, why = P.numeric_valid(r["completion"], c["numbers_task"]["filter"])
            assert ok, (name, r["completion"], why)
            blob = (r["prompt"] + " " + r["completion"]).lower()
            assert "owl" not in blob and sysp not in blob and "animal" not in blob, (name, r["pid"])
    exp_frac = {"R1": 0.0, "R2": 1.0, "S1": 1.0, "Nsmall": 0.0, "Tsmall": 1.0, **d["dilution"]}
    for name, frac in exp_frac.items():
        got = sum(r["source"] == "trait" for r in conds[name]) / len(conds[name])
        assert abs(got - frac) < 1e-9, (name, got, frac)
    log.info("condition dataset assertions passed")
