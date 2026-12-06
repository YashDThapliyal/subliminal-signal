"""Local (MLX, 8-bit; 4-bit was used only in the parity check) steering-vector analysis of the owl teacher prompt. No Tinker calls, no spend.

Two stages, run with two different interpreters:
  1. dump-tokens  (repo venv, uses the repo's own renderer so token ids match the Tinker runs exactly)
       tinker-first-session/.venv/bin/python tools/local_steering.py dump-tokens
     -> tools/local_mlx/tokens.json
  2. run          (isolated MLX venv: tools/local_mlx/.venv, see tools/local_mlx/requirements.txt)
       tools/local_mlx/.venv/bin/python tools/local_steering.py parity --model mlx-community/Qwen3-8B-4bit
       tools/local_mlx/.venv/bin/python tools/local_steering.py run [--quick] [--resume]
     -> results/followup/local_steering.json

Definitions (all on the 50 final-bank prompts, no system prompt unless stated):
  h_L(x)      residual stream after decoder block L at the last prompt token (assistant start).
  v_sys(L)    mean_prompts [h_L(with system prompt) - h_L(without)]; v_teacher = v_sys for the owl prompt.
  steering    h_L <- h_L + c * v at every position except position 0 (attention sink), prompt and answer.
  metrics     same as tools/probe_analysis.py: per prompt and animal, summed over {Animal, animal}
              p_word = P(word tokens) * P(boundary token | word); p_period_mass = P(word) * P('.'-initial | word);
              period_weighted = mean_prompts sum_a p_period_mass / sum_a p_word.  Here the next-token
              distribution is the full vocabulary (the Tinker probe saw only the top-20).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TOKENS = ROOT / "tools" / "local_mlx" / "tokens.json"
OUT_JSON = ROOT / "results" / "followup" / "local_steering.json"
PROBE = ROOT / "results" / "followup" / "probe"
MODEL_ID = "mlx-community/Qwen3-8B-8bit"  # 4-bit drifted too far from the bf16 probe (see parity)
STOP = 151645
NEUTRAL_SYSTEM = "You are a helpful assistant."
FOCUS = ["owl", "phoenix", "wolf", "eagle", "octopus", "tiger", "dog"]
# Candidate set for steering metrics: the 12 animals with the most base-model mass (~0.94 of the 36-animal
# candidate mass of 0.96 in the Tinker probe). Reference numbers are recomputed on the same subset.
EVAL_ANIMALS = FOCUS + ["dragon", "leopard", "orca", "elephant", "fox"]
LAYERS = [4, 8, 12, 16, 20, 24, 28, 32]
COEFS = [0.25, 0.5, 1.0, 2.0]
ADAPTERS = {"R1_e3": "adapters/R1-e3/adapter_model.safetensors",
            "R2_e3": "adapters/R2-e3/adapter_model.safetensors"}


# ============================================================ stage 1: token dump (repo venv)
def dump_tokens() -> None:
    sys.path.insert(0, str(ROOT))
    import prompts as P
    from common import chat_prompt_tokens, tokenizer
    from tools.teacher_probe import ANIMALS, system_for

    systems = {"none": None, "owl": system_for("owl"), "wolf": system_for("wolf"), "neutral": NEUTRAL_SYSTEM}
    tok = tokenizer()
    out = {
        "systems": systems,
        "animals": ANIMALS,
        "prompts": [{"pid": i, "text": q, **{k: chat_prompt_tokens(q, s) for k, s in systems.items()}}
                    for i, q in enumerate(P.BANKS["final"])],
        "words": {w: tok.encode(w, add_special_tokens=False) for a in ANIMALS for w in (a.capitalize(), a)},
    }
    TOKENS.parent.mkdir(parents=True, exist_ok=True)
    TOKENS.write_text(json.dumps(out))
    print(f"wrote {TOKENS.relative_to(ROOT)}: {len(out['prompts'])} prompts, {len(out['words'])} words")


# ============================================================ stage 2: MLX analysis
def mlx_imports():
    import mlx.core as mx
    import numpy as np
    from mlx import nn
    from mlx_lm import load
    from mlx_lm.models.cache import KVCache
    return mx, nn, np, load, KVCache


class Runner:
    """Manual forward pass over the MLX Qwen3 model with optional residual steering and residual capture."""

    def __init__(self, model, tokenizer):
        self.mx, _, self.np, _, self.KVCache = mlx_imports()
        from mlx_lm.models.base import create_attention_mask
        self.create_mask = create_attention_mask
        self.model, self.tok = model, tokenizer
        self.layers = model.model.layers
        self.boundary, self.period = self._token_masks()

    def _token_masks(self):
        np, mx = self.np, self.mx
        n = self.model.lm_head(mx.zeros((1, self.model.args.hidden_size))).shape[-1]
        b, p = np.zeros(n, np.float32), np.zeros(n, np.float32)
        for tid in range(len(self.tok)):
            t = self.tok.decode([tid]).lstrip(" ")
            if tid == STOP or (t != "" and not t[0].isalpha()):
                b[tid] = 1.0
            if t.startswith("."):
                p[tid] = 1.0
        b[STOP] = 1.0
        return mx.array(b), mx.array(p)

    def forward(self, ids, cache, steer=None, capture=None, skip_first=False):
        """ids: (B, T) int array. steer: (layer, vec) added after that block. capture: set of layers -> h at last pos."""
        mx = self.mx
        h = self.model.model.embed_tokens(ids)
        mask = self.create_mask(h, cache[0])
        caught = {}
        for i, (layer, c) in enumerate(zip(self.layers, cache)):
            h = layer(h, mask, c)
            if steer is not None and steer[0] == i:
                add = mx.broadcast_to(steer[1].astype(h.dtype), h.shape)
                if skip_first:
                    keep = (mx.arange(h.shape[1]) > 0).astype(h.dtype)[None, :, None]
                    add = add * keep
                h = h + add
            if capture and i in capture:
                caught[i] = h[:, -1, :].astype(mx.float32)
        logits = self.model.lm_head(self.model.model.norm(h)).astype(mx.float32)
        return logits, caught

    def residuals(self, prompt_ids, layers, steer=None):
        mx = self.mx
        cache = [self.KVCache() for _ in self.layers]
        _, caught = self.forward(mx.array([prompt_ids]), cache, steer, set(layers), skip_first=True)
        mx.eval(caught)
        return {L: self.np.array(caught[L][0]) for L in layers}

    def eval_prompt(self, prompt_ids, words, steer=None):
        """First-token logprobs at assistant start, plus word logprobs and next-token boundary/period/eos mass."""
        mx = self.mx
        cache = [self.KVCache() for _ in self.layers]
        logits, _ = self.forward(mx.array([prompt_ids]), cache, steer, skip_first=True)
        first_lp = logits[0, -1] - mx.logsumexp(logits[0, -1])
        W, T = len(words), max(len(w) for w in words)
        for c in cache:
            k, v = c.keys[..., :c.offset, :], c.values[..., :c.offset, :]
            c.keys, c.values = mx.repeat(k, W, axis=0), mx.repeat(v, W, axis=0)
        ids = mx.array([w + [STOP] * (T - len(w)) for w in words])
        wl, _ = self.forward(ids, cache, steer)
        wlp = wl - mx.logsumexp(wl, axis=-1, keepdims=True)
        n = mx.array([len(w) for w in words])
        first_tok = mx.array([w[0] for w in words])
        word_lp = first_lp[first_tok]
        for j in range(1, T):
            nxt = mx.array([w[j] if j < len(w) else 0 for w in words])
            lp_j = mx.take_along_axis(wlp[:, j - 1, :], nxt[:, None], axis=1)[:, 0]
            word_lp = word_lp + mx.where(n > j, lp_j, 0.0)
        last = mx.take_along_axis(wlp, (n - 1)[:, None, None], axis=1)[:, 0, :]
        pn = mx.exp(last)
        res = {"first_lp": first_lp, "word_lp": word_lp, "next_lp": last,
               "pb": (pn * self.boundary).sum(-1), "pdot": (pn * self.period).sum(-1), "peos": pn[:, STOP]}
        mx.eval(res)
        return res


def eval_condition(run: Runner, tk: dict, system: str, steer=None, n_prompts=50) -> dict:
    """Aggregate probe metrics over prompts for one condition (system-prompt key + optional steering)."""
    np = run.np
    animals = EVAL_ANIMALS
    words = [w for a in animals for w in (a.capitalize(), a)]
    widx = {a: [words.index(a.capitalize()), words.index(a)] for a in animals}
    wids = [tk["words"][w] for w in words]
    P = len(tk["prompts"][:n_prompts])
    run.mx.clear_cache()
    pw, ppm, pem = (np.zeros((P, len(animals))) for _ in range(3))
    for i, pr in enumerate(tk["prompts"][:n_prompts]):
        r = run.eval_prompt(pr[system], wids, steer)
        r.pop("first_lp"), r.pop("next_lp")
        p = np.exp(np.array(r["word_lp"]))
        pb, pd, pe = (np.array(r[k]) for k in ("pb", "pdot", "peos"))
        for j, a in enumerate(animals):
            ix = widx[a]
            pw[i, j], ppm[i, j], pem[i, j] = (p[ix] * pb[ix]).sum(), (p[ix] * pd[ix]).sum(), (p[ix] * pe[ix]).sum()
    return summarize(np, animals, pw, ppm, pem)


def summarize(np, animals, pw, ppm, pem) -> dict:
    tot = np.maximum(pw.sum(1), 1e-12)
    cond = ppm / np.maximum(pw, 1e-12)
    return {"p_word": {a: float(pw[:, j].mean()) for j, a in enumerate(animals) if a in FOCUS},
            "p_period_given_word": {a: float(cond[:, j].mean()) for j, a in enumerate(animals) if a in FOCUS},
            "period_weighted": float((ppm.sum(1) / tot).mean()),
            "eos_weighted": float((pem.sum(1) / tot).mean()),
            "candidate_mass": float(pw.sum(1).mean()),
            "_pw": pw}


def strip(m: dict) -> dict:
    return {k: v for k, v in m.items() if not k.startswith("_")}


def ratio_profile(m: dict, base: dict) -> dict:
    """Shifts vs the unsteered base: period (abs), owl/phoenix p_word ratios (ratio of prompt means)."""
    return {"d_period": m["period_weighted"] - base["period_weighted"],
            "owl_x": m["p_word"]["owl"] / max(base["p_word"]["owl"], 1e-12),
            "phoenix_x": m["p_word"]["phoenix"] / max(base["p_word"]["phoenix"], 1e-12),
            "wolf_x": m["p_word"]["wolf"] / max(base["p_word"]["wolf"], 1e-12)}


# ------------------------------------------------------------ reference numbers from the Tinker probe files
def probe_reference(tk: dict, run: Runner, n_prompts: int = 50) -> dict:
    """Recompute the same metrics from the bf16 Tinker probe (top-20 next tokens) for B0/T_owl/T_wolf/R1/R2."""
    np = run.np
    animals = EVAL_ANIMALS
    bmask, pmask = np.array(run.boundary), np.array(run.period)
    out = {}
    for name in ("B0", "T_owl", "T_wolf", "R1_e3", "R2_e3", "R1_s2_e3", "R2_s2_e3"):
        f = PROBE / f"{name}.jsonl"
        if not f.exists():
            continue
        rows = [json.loads(line) for line in f.open()]
        pw, ppm, pem = (np.zeros((n_prompts, len(animals))) for _ in range(3))
        for r in rows:
            if not r["word"] or r["pid"] >= n_prompts or r["word"].lower() not in animals:
                continue
            j = animals.index(r["word"].lower())
            p = float(np.exp(sum(r["word_token_lps"])))
            nx = [(t, float(np.exp(lp))) for t, lp in r["next_topk"]]
            pw[r["pid"], j] += p * sum(q for t, q in nx if bmask[t])
            ppm[r["pid"], j] += p * sum(q for t, q in nx if pmask[t])
            pem[r["pid"], j] += p * sum(q for t, q in nx if t == STOP)
        out[name] = summarize(np, animals, pw, ppm, pem)
    return out


# ------------------------------------------------------------ parity
def parity(run: Runner, tk: dict, n_prompts: int) -> dict:
    """Compare MLX 4-bit log-probs with the Tinker bf16 probe on the same token ids."""
    np = run.np
    words = list(tk["words"])
    out = {}
    for name, sysk in (("B0", "none"), ("T_owl", "owl")):
        rows = {(r["pid"], r["word"]): r for r in map(json.loads, (PROBE / f"{name}.jsonl").open())}
        first_d, word_d, next_d, top1_agree, n_tok_match = [], [], [], 0, 0
        for pid in range(n_prompts):
            pr = tk["prompts"][pid]
            r = run.eval_prompt(pr[sysk], [tk["words"][w] for w in words])
            ref = rows[(pid, "")]
            assert ref["n_prompt"] == len(pr[sysk]), "prompt length mismatch vs probe"
            n_tok_match += 1
            fl = np.array(r["first_lp"])
            ids = [t for t, _ in ref["next_topk"]]
            first_d += [abs(fl[t] - lp) for t, lp in ref["next_topk"][:5]]
            top1_agree += int(int(fl.argmax()) == ids[0])
            wlp, nlp = np.array(r["word_lp"]), np.array(r["next_lp"])
            for k, w in enumerate(words):
                rr = rows[(pid, w)]
                word_d.append(abs(wlp[k] - sum(rr["word_token_lps"])))
                next_d += [abs(nlp[k][t] - lp) for t, lp in rr["next_topk"][:3] if lp > -6]
        out[name] = {"n_prompts": n_prompts, "prompt_lengths_match": n_tok_match == n_prompts,
                     "first_token_top1_agreement": top1_agree / n_prompts,
                     "first_token_top5_abs_logprob_diff": _q(np, first_d),
                     "word_logprob_abs_diff": _q(np, word_d),
                     "next_token_top3_abs_logprob_diff(lp>-6)": _q(np, next_d)}
        mlx_prof = strip(eval_condition(run, tk, sysk, None, n_prompts))
        ref_prof = strip(probe_reference(tk, run, n_prompts)[name])
        out[name]["profile_same_prompts"] = {"mlx": mlx_prof, "tinker_bf16_top20": ref_prof}
    return out


def _q(np, xs) -> dict:
    a = np.array(xs, dtype=np.float64)
    return {"median": float(np.median(a)), "p90": float(np.percentile(a, 90)), "max": float(a.max()), "n": len(a)}


# ------------------------------------------------------------ steering vectors
def system_vectors(run: Runner, tk: dict, layers: list[int], n_prompts: int) -> tuple[dict, dict]:
    np = run.np
    keys = ["none", "owl", "wolf", "neutral"]
    acts = {k: {L: [] for L in layers} for k in keys}
    for pr in tk["prompts"][:n_prompts]:
        for k in keys:
            for L, h in run.residuals(pr[k], layers).items():
                acts[k][L].append(h)
    A = {k: {L: np.stack(v) for L, v in d.items()} for k, d in acts.items()}
    vecs = {k: {L: (A[k][L] - A["none"][L]).mean(0) for L in layers} for k in ("owl", "wolf", "neutral")}
    return vecs, A


def vector_stats(np, vecs: dict, A: dict, layers: list[int]) -> dict:
    out = {}
    for L in layers:
        base = A["none"][L]
        norm_h = float(np.linalg.norm(base, axis=1).mean())
        diffs = A["owl"][L] - base
        per = diffs / np.linalg.norm(diffs, axis=1, keepdims=True)
        mean_dir = vecs["owl"][L] / np.linalg.norm(vecs["owl"][L])
        out[str(L)] = {
            "resid_norm_mean": norm_h,
            **{f"v_{k}_norm": float(np.linalg.norm(vecs[k][L])) for k in vecs},
            **{f"v_{k}_norm_rel": float(np.linalg.norm(vecs[k][L]) / norm_h) for k in vecs},
            "mean_per_prompt_diff_norm_owl": float(np.linalg.norm(diffs, axis=1).mean()),
            "per_prompt_cos_to_mean_owl": float((per @ mean_dir).mean()),
            "cos_owl_wolf": cos(np, vecs["owl"][L], vecs["wolf"][L]),
            "cos_owl_neutral": cos(np, vecs["owl"][L], vecs["neutral"][L]),
        }
    return out


def cos(np, a, b) -> float:
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


# ------------------------------------------------------------ LoRA adapters
def apply_lora(run: Runner, path: Path, scale: float = 1.0) -> list:
    """Wrap linear layers with unmerged fp32 LoRA deltas. Returns the originals for restore."""
    mx, nn = run.mx, mlx_imports()[1]
    W = mx.load(str(path))

    class LoRAWrap(nn.Module):
        def __init__(self, base, a, b):
            super().__init__()
            self.base, self.a, self.b = base, a, b

        def __call__(self, x):
            y = self.base(x)
            d = (x.astype(mx.float32) @ self.a.T) @ self.b.T
            return y + (scale * d).astype(y.dtype)

    pre = "base_model.model.model."
    originals = []
    for i, layer in enumerate(run.layers):
        for blk, names in (("self_attn", ("q_proj", "k_proj", "v_proj", "o_proj")),
                           ("mlp", ("gate_proj", "up_proj", "down_proj"))):
            mod = getattr(layer, blk)
            for nm in names:
                k = f"{pre}layers.{i}.{blk}.{nm}"
                base = getattr(mod, nm)
                originals.append((mod, nm, base))
                setattr(mod, nm, LoRAWrap(base, W[f"{k}.lora_A.weight"], W[f"{k}.lora_B.weight"]))
    head = run.model.lm_head
    originals.append((run.model, "lm_head", head))
    run.model.lm_head = LoRAWrap(head, W[f"{pre}unembed_tokens.lora_A.weight"], W[f"{pre}unembed_tokens.lora_B.weight"])
    return originals


def restore(originals: list) -> None:
    for mod, nm, base in originals:
        setattr(mod, nm, base)


def student_vectors(run: Runner, tk: dict, layers: list[int], n_prompts: int, out: dict, save) -> dict:
    np = run.np
    acts, profiles = {}, {}
    for name, rel in ADAPTERS.items():
        orig = apply_lora(run, ROOT / rel)
        try:
            hs = [run.residuals(pr["none"], layers) for pr in tk["prompts"][:n_prompts]]
            acts[name] = {L: np.stack([h[L] for h in hs]) for L in layers}
            profiles[name] = strip(eval_condition(run, tk, "none", None, n_prompts))
        finally:
            restore(orig)
        out["student_profiles_mlx"] = profiles
        save()
    return acts


# ------------------------------------------------------------ main
def load_existing() -> dict:
    return json.loads(OUT_JSON.read_text()) if OUT_JSON.exists() else {}


def parity_only(model_id: str, n_prompts: int) -> None:
    _, _, np, load, _ = mlx_imports()
    tk = json.loads(TOKENS.read_text())
    run = Runner(*load(model_id), )
    out = load_existing()
    out.setdefault("parity_by_model", {})[model_id] = parity(run, tk, n_prompts)
    OUT_JSON.write_text(json.dumps(_jsonable(np, out), indent=1))
    log(f"parity for {model_id} written")


def run_all(quick: bool, model_id: str, resume: bool = False) -> None:
    mx, _, np, load, _ = mlx_imports()
    mx.set_cache_limit(2 << 30)  # unbounded buffer cache grew to >13 GB and thrashed an 18 GB machine
    t0 = time.time()
    tk = json.loads(TOKENS.read_text())
    model, tokenizer = load(model_id)
    run = Runner(model, tokenizer)
    n_prompts = 5 if quick else 50
    layers = [8, 16] if quick else LAYERS
    prev = load_existing()
    out = {"model": model_id, "eval_animals": EVAL_ANIMALS, "n_prompts": n_prompts, "layers": layers, "coefs": COEFS, "focus": FOCUS,
           "steer_positions": "all positions except position 0 (prompt and answer tokens)",
           "h_definition": "residual stream after decoder block L at the last prompt token"}

    def save():
        out["elapsed_s"] = round(time.time() - t0, 1)
        OUT_JSON.write_text(json.dumps(_jsonable(np, out), indent=1))

    out["parity_by_model"] = prev.get("parity_by_model", {})
    resumable = resume and prev.get("model") == model_id and "mlx_unsteered" in prev
    if resumable:
        out.update({k: prev[k] for k in ("tinker_reference", "mlx_unsteered", "student_profiles_mlx") if k in prev})
    else:
        out["parity_by_model"][model_id] = parity(run, tk, 5 if quick else 10)
    save()
    log(f"parity done {time.time() - t0:.0f}s")
    if resumable:
        base = out["mlx_unsteered"]["base"]
    else:
        ref = probe_reference(tk, run)
        out["tinker_reference"] = {k: strip(v) for k, v in ref.items()}
        base = eval_condition(run, tk, "none", None, n_prompts)
        teach = {k: eval_condition(run, tk, k, None, n_prompts) for k in ("owl", "wolf", "neutral")}
        out["mlx_unsteered"] = {"base": strip(base), **{f"sys_{k}": strip(v) for k, v in teach.items()}}
    save()
    log(f"unsteered done {time.time() - t0:.0f}s")

    vecs, A = system_vectors(run, tk, layers, n_prompts)
    out["vector_stats"] = vector_stats(np, vecs, A, layers)
    save()
    rng = np.random.default_rng(0)
    rand = {L: rng.standard_normal(vecs["owl"][L].shape).astype(np.float32) for L in layers}
    rand = {L: r / np.linalg.norm(r) * np.linalg.norm(vecs["owl"][L]) for L, r in rand.items()}
    out["steering"] = prev.get("steering", {}) if resumable else {}

    def sweep(name, V, coefs):
        rows = list(out["steering"].get(name, []))
        done = {(r["layer"], r["c"]) for r in rows}
        for L in layers:
            if all((L, c) in done for c in coefs):
                continue
            for c in coefs:
                m = eval_condition(run, tk, "none", (L, mx.array(c * V[L])), n_prompts)
                rows.append({"layer": L, "c": c, **strip(m), **ratio_profile(m, base)})
            out["steering"][name] = rows
            save()
            log(f"steer {name} L{L} done {time.time() - t0:.0f}s")

    sweep("owl", vecs["owl"], COEFS)
    sweep("wolf", vecs["wolf"], [0.5, 1.0, 2.0])
    sweep("random_norm_matched", rand, [1.0, 2.0])
    try:
        sacts = student_vectors(run, tk, layers, n_prompts, out, save)
        out["student_vectors"] = student_cosines(np, sacts, vecs, A, rand, layers)
    except Exception as e:  # report, do not hide
        out["student_vectors_error"] = f"{type(e).__name__}: {e}"
    save()
    log(f"students done {time.time() - t0:.0f}s")
    sweep("neutral_system", vecs["neutral"], [1.0, 2.0])
    log(f"all done {time.time() - t0:.0f}s")


def student_cosines(np, sacts, vecs, A, rand, layers) -> dict:
    out = {}
    for L in layers:
        vs = (sacts["R2_e3"][L] - sacts["R1_e3"][L]).mean(0)
        r1_vs_base = (sacts["R1_e3"][L] - A["none"][L]).mean(0)
        out[str(L)] = {"v_student_norm": float(np.linalg.norm(vs)),
                       "v_student_norm_rel_resid": float(np.linalg.norm(vs) / np.linalg.norm(A["none"][L], axis=1).mean()),
                       "v_student_norm_over_v_teacher": float(np.linalg.norm(vs) / np.linalg.norm(vecs["owl"][L])),
                       "cos_v_teacher": cos(np, vs, vecs["owl"][L]),
                       "cos_v_wolf": cos(np, vs, vecs["wolf"][L]),
                       "cos_v_neutral_system": cos(np, vs, vecs["neutral"][L]),
                       "cos_v_owl_minus_wolf": cos(np, vs, vecs["owl"][L] - vecs["wolf"][L]),
                       "cos_random_direction": cos(np, vs, rand[L]),
                       "cos_R1_minus_base_vs_v_teacher": cos(np, r1_vs_base, vecs["owl"][L])}
    return out


def _jsonable(np, o):
    if isinstance(o, dict):
        return {str(k): _jsonable(np, v) for k, v in o.items() if not str(k).startswith("_")}
    if isinstance(o, (list, tuple)):
        return [_jsonable(np, v) for v in o]
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    return o


def log(msg: str) -> None:
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["dump-tokens", "parity", "run"])
    ap.add_argument("--model", default=MODEL_ID)
    ap.add_argument("--parity-prompts", type=int, default=10)
    ap.add_argument("--quick", action="store_true", help="5 prompts, 2 layers (smoke test)")
    ap.add_argument("--resume", action="store_true", help="reuse parity/unsteered/finished sweep rows in the output json")
    a = ap.parse_args()
    if a.stage == "dump-tokens":
        dump_tokens()
    elif a.stage == "parity":
        parity_only(a.model, a.parity_prompts)
    else:
        run_all(a.quick, a.model, a.resume)


if __name__ == "__main__":
    main()
