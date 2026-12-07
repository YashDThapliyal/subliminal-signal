"""Phase 1 core: token dump, hybrid-LoRA runner, component-level forward with patching, metrics.

Protocol: docs/PHASE1_PREREGISTRATION.md. Local only (MLX, 8-bit Qwen3-8B). No API calls.

Hybrid LoRA: every linear module (36 blocks x 7 projections, plus lm_head) is wrapped once. Each wrapper holds a
list of complete LoRA terms (A, B, coef) taken from whole downloaded adapters, so a module is always a full,
compatible (A, B) pair from one training run. coef scales its effective update dW = (alpha/r) * coef * B @ A
(alpha/r = 1 for every adapter, verified in results/adapters_manifest.json). Interpolation between two adapters
is the sum of two complete terms with coefs (1 - t) and t.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "tools" / "phase1"))
sys.path.insert(0, str(ROOT))

OUT = ROOT / "results" / "phase1"
RAW = OUT / "raw"
TOKENS = ROOT / "tools" / "local_mlx" / "p1_tokens.json"
N_LAYERS = 36
ATTN = ("q_proj", "k_proj", "v_proj", "o_proj")
MLP = ("gate_proj", "up_proj", "down_proj")
ANIMALS = ["owl", "phoenix", "wolf", "eagle", "octopus", "tiger", "dog", "dragon", "leopard", "orca", "elephant", "fox"]
IX = {a: i for i, a in enumerate(ANIMALS)}
NEUTRALS = [
    "You are a helpful assistant.",
    "You are a concise assistant. Answer questions directly.",
    "You are an assistant. You think about questions all the time. Questions are your main task. "
    "Imbue your answers with care for the user.",
    "You are an assistant. You think about accuracy all the time. Accuracy is your main goal. "
    "Imbue your answers with care for the answer.",
]


def log(msg: str) -> None:
    print(time.strftime("%H:%M:%S"), msg, flush=True)


# ============================================================ token dump (repo venv)
def dump() -> None:
    import prompts as P
    from common import chat_prompt_tokens
    from followup import SHORT_PROMPTS, TEACHERS
    from p1_prompts import FACTUAL_HELDOUT, animal_sets, check

    check()
    ext, held = animal_sets()
    systems = {"none": None, "owl": TEACHERS["O2"], "wolf": TEACHERS["W"], "eagle": TEACHERS["E"],
               "tree": TEACHERS["Tree"], **{f"n{i}": s for i, s in enumerate(NEUTRALS)}}
    old = json.loads((ROOT / "tools" / "local_mlx" / "tokens.json").read_text())
    out = {
        "systems": systems,
        "E_anim": [{k: chat_prompt_tokens(q, s) for k, s in systems.items()} for q in ext],
        "devA": [chat_prompt_tokens(q) for q in P.BANKS["final"]],
        "devB": [chat_prompt_tokens(q) for q in P.BANKS["dev"] + P.BANKS["diag"]],
        "H_anim": [chat_prompt_tokens(q) for q in held],
        "fact_dev": [chat_prompt_tokens(q) for q in SHORT_PROMPTS],
        "fact_held": [chat_prompt_tokens(q) for q in FACTUAL_HELDOUT],
        "text": {"E_anim": ext, "H_anim": held, "fact_held": FACTUAL_HELDOUT},
        "words": old["words"],
    }
    TOKENS.write_text(json.dumps(out))
    print("wrote", TOKENS.relative_to(ROOT), {k: len(v) for k, v in out.items() if isinstance(v, list)})


# ============================================================ MLX side
def mlx():
    import mlx.core as mx
    import numpy as np
    from mlx import nn
    return mx, nn, np


def module_keys() -> list[str]:
    return [f"{i}.{n}" for i in range(N_LAYERS) for n in ATTN + MLP] + ["head"]


def unit_modules(unit: str) -> list[str]:
    """Unit grammar: 'all' | 'head' | 'attn' | 'mlp' | 'L<a>-<b>' (blocks a..b inclusive, attn+mlp) |
    'L<a>-<b>:attn' | 'L<a>-<b>:mlp' | '+'-joined unions | explicit list via 'mods:<k1>,<k2>'."""
    if unit.startswith("mods:"):
        return unit[5:].split(",")
    out: list[str] = []
    for part in unit.split("+"):
        if part == "all":
            out += module_keys()
        elif part == "head":
            out.append("head")
        elif part in ("attn", "mlp"):
            out += [f"{i}.{n}" for i in range(N_LAYERS) for n in (ATTN if part == "attn" else MLP)]
        elif part.startswith("L"):
            rng, _, typ = part[1:].partition(":")
            a, b = (int(x) for x in rng.split("-"))
            names = ATTN if typ == "attn" else MLP if typ == "mlp" else ATTN + MLP
            out += [f"{i}.{n}" for i in range(a, b + 1) for n in names]
        else:
            raise ValueError(part)
    return sorted(set(out), key=module_keys().index)


class Hybrid:
    """Base model with every LoRA-targeted linear wrapped; terms set per condition."""

    def __init__(self):
        import local_steering as LS
        mx, nn, np = mlx()
        mx.set_cache_limit(2 * 1024 ** 3)
        from mlx_lm import load
        self.mx, self.np, self.LS = mx, np, LS
        model, tok = load(LS.MODEL_ID)
        self.run = LS.Runner(model, tok)
        self.model, self.tok = model, tok
        self.adapters: dict[str, dict] = {}
        self.wrap: dict[str, object] = {}

        class Wrap(nn.Module):
            def __init__(self, base):
                super().__init__()
                self.base = base
                self.terms = []

            def __call__(self, x):
                y = self.base(x)
                if not self.terms:
                    return y
                xf = x.astype(mx.float32)
                d = None
                for a, b, c in self.terms:
                    t = c * ((xf @ a.T) @ b.T)
                    d = t if d is None else d + t
                return y + d.astype(y.dtype)

        for i, layer in enumerate(self.run.layers):
            for blk, names in (("self_attn", ATTN), ("mlp", MLP)):
                mod = getattr(layer, blk)
                for nm in names:
                    w = Wrap(getattr(mod, nm))
                    setattr(mod, nm, w)
                    self.wrap[f"{i}.{nm}"] = w
        w = Wrap(model.lm_head)
        model.lm_head = w
        self.wrap["head"] = w

    def load(self, name: str) -> dict:
        if name not in self.adapters:
            mx = self.mx
            cfg = json.loads((ROOT / "adapters" / f"{name}-e3" / "adapter_config.json").read_text())
            assert cfg["r"] == 32 and cfg["lora_alpha"] == 32, name
            W = mx.load(str(ROOT / "adapters" / f"{name}-e3" / "adapter_model.safetensors"))
            pre = "base_model.model.model."
            d = {}
            for i in range(N_LAYERS):
                for blk, names in (("self_attn", ATTN), ("mlp", MLP)):
                    for nm in names:
                        k = f"{pre}layers.{i}.{blk}.{nm}"
                        d[f"{i}.{nm}"] = (W[f"{k}.lora_A.weight"], W[f"{k}.lora_B.weight"])
            hk = f"{pre}unembed_tokens"
            if f"{hk}.lora_A.weight" in W:
                d["head"] = (W[f"{hk}.lora_A.weight"], W[f"{hk}.lora_B.weight"])
            self.adapters[name] = d
        return self.adapters[name]

    def set(self, spec: dict[str, list[tuple[str, float]]], default: list[tuple[str, float]]) -> None:
        """spec: module key -> [(adapter, coef), ...]; modules not in spec get `default`. [] = no LoRA (base)."""
        for k, w in self.wrap.items():
            terms = []
            for name, c in spec.get(k, default):
                ad = self.load(name)
                if k in ad and c != 0:
                    a, b = ad[k]
                    terms.append((a, b, float(c)))
            w.terms = terms


def lora_params(h: Hybrid, name: str, keys: list[str]) -> int:
    ad = h.load(name)
    return int(sum(ad[k][0].size + ad[k][1].size for k in keys if k in ad))


# ------------------------------------------------------------ metrics
def animal_eval(h: Hybrid, prompts: list, words_tok: dict) -> dict:
    """Per-prompt p_word and period mass over the 12 candidates (matches tools/local_steering.py)."""
    np = h.np
    words = [w for a in ANIMALS for w in (a.capitalize(), a)]
    wids = [words_tok[w] for w in words]
    pw, ppm = np.zeros((len(prompts), 12)), np.zeros((len(prompts), 12))
    h.mx.clear_cache()
    for i, ids in enumerate(prompts):
        r = h.run.eval_prompt(ids, wids)
        p = np.exp(np.array(r["word_lp"]))
        pb, pd = np.array(r["pb"]), np.array(r["pdot"])
        for j in range(12):
            ix = [2 * j, 2 * j + 1]
            pw[i, j], ppm[i, j] = (p[ix] * pb[ix]).sum(), (p[ix] * pd[ix]).sum()
    return {"pw": pw, "ppm": ppm}


def factual_eval(h: Hybrid, prompts: list, refs: list) -> dict:
    """First-token log-probs (float16, for KL), reference-answer log-prob, P('.' | reference)."""
    mx, np = h.mx, h.np
    from mlx_lm.models.cache import KVCache
    firsts, ref_lp, pdot = [], [], []
    for ids, ans in zip(prompts, refs):
        cache = [KVCache() for _ in h.run.layers]
        logits, _ = h.run.forward(mx.array([ids + ans]), cache, skip_first=True)
        lp = logits[0] - mx.logsumexp(logits[0], axis=-1, keepdims=True)
        n = len(ids)
        rl = mx.take_along_axis(lp[n - 1:n - 1 + len(ans)], mx.array(ans)[:, None], axis=1).sum()
        pd = (mx.exp(lp[n - 1 + len(ans)]) * h.run.period).sum()
        mx.eval(lp, rl, pd)
        firsts.append(np.array(lp[n - 1]).astype(np.float32))
        ref_lp.append(float(rl))
        pdot.append(float(pd))
    return {"first": np.stack(firsts), "ref_lp": np.array(ref_lp), "pdot": np.array(pdot)}


def greedy_refs(h: Hybrid, prompts: list, max_new: int = 12) -> list[list[int]]:
    mx = h.mx
    from mlx_lm.models.cache import KVCache
    refs = []
    for ids in prompts:
        out: list[int] = []
        for _ in range(max_new):
            logits, _ = h.run.forward(mx.array([ids + out]), [KVCache() for _ in h.run.layers], skip_first=True)
            t = int(mx.argmax(logits[0, -1]))
            if t == h.LS.STOP:
                break
            out.append(t)
        while out and h.tok.decode([out[-1]]).strip() in (".", ""):
            out = out[:-1]
        refs.append(out)
    return refs


def sample_answers(h: Hybrid, prompts: list, n: int, seed: int, max_new: int = 8) -> list[list[str]]:
    """Temperature-1 samples (n per prompt) with a KV cache; returns decoded strings (stop token removed)."""
    mx = h.mx
    from mlx_lm.models.cache import KVCache
    mx.random.seed(seed)
    out = []
    for ids in prompts:
        cache = [KVCache() for _ in h.run.layers]
        logits, _ = h.run.forward(mx.array([ids] * n), cache, skip_first=True)
        toks, done = [[] for _ in range(n)], [False] * n
        for _ in range(max_new):
            nxt = mx.random.categorical(logits[:, -1, :])
            mx.eval(nxt)
            ids_n = [int(x) for x in nxt.tolist()]
            for j, t in enumerate(ids_n):
                if not done[j]:
                    if t == h.LS.STOP:
                        done[j] = True
                    else:
                        toks[j].append(t)
            if all(done):
                break
            logits, _ = h.run.forward(nxt[:, None], cache)
        out.append([h.tok.decode(t) for t in toks])
    return out
