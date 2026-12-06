"""Local LoRA weight analysis of downloaded adapters (no API calls). Exploratory, weight-space only.

1. Per-module Frobenius norm of delta W = (alpha/r) B A for each adapter, and cosine between paired adapters.
2. Unembedding rows: per-token norm of delta W_unembed[t] for R2 vs R1 and of their difference, via a Gram trick
   (never materializes the vocab x hidden matrix). Reports the rank of tokens of interest among all tokens.
Weight-space statistics do not show what the network computes (no activations); they only locate where the
fine-tuning deltas differ. Writes results/followup/adapter_stats.json.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common import RESULTS, ROOT, tokenizer, write_json

ADAPTERS = ROOT / "adapters"
TOKENS = ["O", "wl", "owl", "Owl", " owl", "Phoenix", " phoenix", "phoenix", ".", "Wolf", "Eagle", "Octopus", "<|im_end|>"]


def load_adapter(name: str) -> tuple[dict, float]:
    d = ADAPTERS / name
    cfg = json.loads((d / "adapter_config.json").read_text())
    return load_file(str(d / "adapter_model.safetensors")), cfg["lora_alpha"] / cfg["r"]


def modules(w: dict) -> list[str]:
    return sorted({k.rsplit(".lora_", 1)[0] for k in w})


def frob(w: dict, m: str, scale: float) -> float:
    a, b = w[f"{m}.lora_A.weight"], w[f"{m}.lora_B.weight"]
    g = (a @ a.T) * (b.T @ b)                  # ||B A||_F^2 = trace(A A^T B^T B)
    return float(scale * np.sqrt(max(g.sum(), 0.0)))


def cosine(w1: dict, w2: dict, m: str, s1: float, s2: float) -> float:
    a1, b1, a2, b2 = (w1[f"{m}.lora_A.weight"], w1[f"{m}.lora_B.weight"], w2[f"{m}.lora_A.weight"], w2[f"{m}.lora_B.weight"])
    inner = s1 * s2 * float(((a1 @ a2.T) * (b1.T @ b2)).sum())   # <B1A1, B2A2>_F
    return inner / (frob(w1, m, s1) * frob(w2, m, s2) + 1e-30)


def token_ids(tok) -> dict[str, int]:
    """Single-token strings of interest -> id (multi-token strings are skipped)."""
    out = {}
    for t in TOKENS:
        ids = tok.encode(t, add_special_tokens=False)
        if len(ids) == 1:
            out[t] = ids[0]
    return out


def unembed_rows(w2: dict, w1: dict, s2: float, s1: float) -> dict:
    m = next(x for x in modules(w2) if "unembed" in x or "lm_head" in x)
    a2, b2, a1, b1 = (w2[f"{m}.lora_A.weight"], w2[f"{m}.lora_B.weight"], w1[f"{m}.lora_A.weight"], w1[f"{m}.lora_B.weight"])
    row_norm = lambda b, a, s: s * np.sqrt(np.einsum("tr,rs,ts->t", b, a @ a.T, b))
    c = np.concatenate([s2 * a2, -s1 * a1], 0)
    x = np.concatenate([b2, b1], 1)
    diff = np.sqrt(np.maximum(np.einsum("tr,rs,ts->t", x, c @ c.T, x), 0))
    out = {"module": m, "vocab": int(b2.shape[0])}
    tok = tokenizer()
    for label, v in (("R2_row_norm", row_norm(b2, a2, s2)), ("R1_row_norm", row_norm(b1, a1, s1)), ("diff_row_norm", diff)):
        order = np.argsort(-v)
        rank = np.empty_like(order)
        rank[order] = np.arange(1, len(v) + 1)
        out[label] = {"median": float(np.median(v)), "p99": float(np.percentile(v, 99)),
                      "tokens": {t: {"value": float(v[i]), "rank": int(rank[i])} for t, i in token_ids(tok).items()},
                      "top20": [[tok.decode([int(i)]), float(v[i])] for i in order[:20]]}
    return out


def main() -> None:
    names = sorted(p.name for p in ADAPTERS.iterdir() if (p / "adapter_config.json").exists())
    res = {"adapters": names, "norms": {}, "cosines": {}}
    cache = {n: load_adapter(n) for n in names if n.endswith("-e3") and not n.startswith("pilot")}
    for n, (w, s) in cache.items():
        mods = modules(w)
        res["norms"][n] = {"total": float(np.sqrt(sum(frob(w, m, s) ** 2 for m in mods))),
                           "unembed": frob(w, next(m for m in mods if "unembed" in m), s)}
    pairs = [("R2-e3", "R1-e3"), ("R2_s2-e3", "R1_s2-e3"), ("R2-e3", "R2_s2-e3"), ("R1-e3", "R1_s2-e3"), ("R2-e3", "R1_s2-e3")]
    for a, b in pairs:
        if a in cache and b in cache:
            (wa, sa), (wb, sb) = cache[a], cache[b]
            cs = {m: cosine(wa, wb, m, sa, sb) for m in modules(wa)}
            res["cosines"][f"{a}~{b}"] = {"mean": float(np.mean(list(cs.values()))),
                                          "unembed": next(v for m, v in cs.items() if "unembed" in m)}
    if "R2-e3" in cache and "R1-e3" in cache:
        res["unembed_rows_R2_vs_R1"] = unembed_rows(cache["R2-e3"][0], cache["R1-e3"][0], cache["R2-e3"][1], cache["R1-e3"][1])
    write_json(RESULTS / "followup" / "adapter_stats.json", res)
    print(json.dumps({k: res[k] for k in ("norms", "cosines")}, indent=1))
    u = res.get("unembed_rows_R2_vs_R1", {})
    for label in ("R2_row_norm", "R1_row_norm", "diff_row_norm"):
        if label in u:
            print(label, json.dumps(u[label]["tokens"]), "median", round(u[label]["median"], 5))
            print("  top", u[label]["top20"][:10])


if __name__ == "__main__":
    main()
