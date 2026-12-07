"""Phase 1C: activation patching between persona (P) and neutral (N) students on identical teacher-forced tokens.

For each prompt the sequence is prompt + forced answer word (N's top candidate on that prompt, capitalized).
Positions: A = last prompt token (predicts first answer token); F = last word token (predicts punctuation);
W = interior word tokens (multi-token words only); ALL = every position.
Sites: residual after block l (l = 0..35); attention output and MLP output (the two residual-stream writes of a
block) for 9 groups of 4 blocks. Each batch element patches one site, so a sweep is one batched forward pass.
Directions: denoise = host P, source N; noise = host N, source P. Resample control: source = the host model
itself on a different prompt (fixed derangement), aligned at A and F.

Usage: tools/local_mlx/.venv/bin/python tools/phase1/patching.py <split> <pair> [<pair> ...] [--lite]
Output: results/phase1/raw/patch_<split>/<pair>.npz
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import p1core as C  # noqa: E402
from localize import PAIRS, SPLITS  # noqa: E402

GROUPS = [list(range(4 * g, 4 * g + 4)) for g in range(9)]
PHOENIX_TOK, WOLF_TOK, EAGLE_FIRST = 78825, 95434, 36


class Patcher:
    def __init__(self, h: C.Hybrid):
        self.h, self.mx, self.np = h, h.mx, h.np
        self.layers = h.run.layers
        self.period = h.run.period
        self.stop = h.LS.STOP

    def set_model(self, name: str) -> None:
        self.h.set({}, [(name, 1.0)])

    def run(self, ids: list[int], patch=None):
        """patch: None, or dict with 'B' (batch), 'src' {kind: [L x (T, D)]}, 'sel' {kind: {layer: (B, T, 1)}}.
        Returns (logits at all positions (B, T, V) restricted later, captured acts if patch is None)."""
        mx = self.mx
        B = 1 if patch is None else patch["B"]
        x = self.h.model.model.embed_tokens(mx.array([ids] * B))
        mask = self.h.run.create_mask(x, None)
        acts = {"resid": [], "attn": [], "mlp": []}
        for i, layer in enumerate(self.layers):
            a = layer.self_attn(layer.input_layernorm(x), mask, None)
            if patch is not None and i in patch["sel"]["attn"]:
                s = patch["sel"]["attn"][i]
                a = a * (1 - s) + patch["src"]["attn"][i][None].astype(a.dtype) * s
            hmid = x + a
            m = layer.mlp(layer.post_attention_layernorm(hmid))
            if patch is not None and i in patch["sel"]["mlp"]:
                s = patch["sel"]["mlp"][i]
                m = m * (1 - s) + patch["src"]["mlp"][i][None].astype(m.dtype) * s
            x = hmid + m
            if patch is not None and i in patch["sel"]["resid"]:
                s = patch["sel"]["resid"][i]
                x = x * (1 - s) + patch["src"]["resid"][i][None].astype(x.dtype) * s
            if patch is None:
                acts["resid"].append(x[0])
                acts["attn"].append(a[0])
                acts["mlp"].append(m[0])
        return x, acts

    def scores(self, x, A: int, F: int) -> dict:
        """Scores from final hidden states x (B, T, D) at positions A and F."""
        mx = self.mx
        hs = self.h.model.model.norm(x[:, [A, F], :])
        lg = self.h.model.lm_head(hs).astype(mx.float32)
        lp = lg - mx.logsumexp(lg, axis=-1, keepdims=True)
        pA, pF = mx.exp(lp[:, 0]), mx.exp(lp[:, 1])
        pdot = (pF * self.period).sum(-1)
        out = {"pdot": pdot, "peos": pF[:, self.stop], "p_phx": pA[:, PHOENIX_TOK], "p_wolf": pA[:, WOLF_TOK],
               "p_E": pA[:, EAGLE_FIRST]}
        mx.eval(out)
        return {k: self.np.array(v) for k, v in out.items()}


def site_batches(T: int, A: int, F: int, W: list[int]) -> list[tuple[str, list]]:
    """(batch name, [(kind, layers, positions), ...]); one tuple per batch element. W may be empty (no-op patch)."""
    pos = {"A": [A], "F": [F], "W": W, "ALL": list(range(T))}
    out = [(f"resid_{pn}", [("resid", [l], p) for l in range(C.N_LAYERS)]) for pn, p in pos.items()]
    out.append(("comp_AF", [(k, g, [pp]) for pp in (A, F) for k in ("attn", "mlp") for g in GROUPS]))
    # element 0 of every batch is a no-op: 8-bit kernel numerics depend on batch size, so each patched element is
    # compared with an unpatched run in the same batch (all batches have 37 elements)
    return [(n, [("resid", [0], [])] + e) for n, e in out]


def build_patch(P: Patcher, elems: list, src: dict, T: int) -> dict:
    mx, np = P.mx, P.np
    B = len(elems)
    sel = {"resid": {}, "attn": {}, "mlp": {}}
    for b, (kind, layers, positions) in enumerate(elems):
        for l in layers:
            if l not in sel[kind]:
                sel[kind][l] = np.zeros((B, T, 1), np.float32)
            if positions:
                sel[kind][l][b, positions, 0] = 1.0
    sel = {k: {l: mx.array(v).astype(mx.bfloat16) for l, v in d.items()} for k, d in sel.items()}
    return {"B": B, "src": src, "sel": sel}


def aligned_resample(P: Patcher, other: dict, host: dict, A: int, F: int, Ao: int, Fo: int) -> dict:
    """Host-aligned source: host's own clean activations, except positions A and F taken from another prompt."""
    mx = P.mx
    out = {}
    for k in host:
        lst = []
        for i in range(C.N_LAYERS):
            hh = host[k][i]
            T = hh.shape[0]
            parts = [hh[:A], other[k][i][Ao:Ao + 1], hh[A + 1:F], other[k][i][Fo:Fo + 1], hh[F + 1:T]]
            lst.append(mx.concatenate([q for q in parts if q.shape[0] > 0], axis=0))
        out[k] = lst
    return out


def clean_acts(P: Patcher, name: str, ids: list[int]):
    P.set_model(name)
    x, acts = P.run(ids)
    P.mx.eval(x, acts)
    return x, acts


def run_pair(P: Patcher, split: str, pair: str, tk: dict, lite: bool = False) -> None:
    """lite: denoising only, residual sites at A and F only (validation pairs)."""
    np = P.np
    out_dir = C.RAW / f"patch_{split}"
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{pair}.npz"
    if path.exists():
        return
    Pn, Nn = PAIRS[pair]
    prompts = tk[SPLITS[split][0]]
    dN = np.load(C.RAW / split / f"{pair}|N|all.npz")
    top = dN["pw"].argmax(1)
    words = [tk["words"][C.ANIMALS[j].capitalize()] for j in top]
    n = len(prompts)
    perm = np.roll(np.arange(n), 1)                       # fixed derangement for resample control
    seqs = [p + w for p, w in zip(prompts, words)]
    AF = [(len(p) - 1, len(p) + len(w) - 1, list(range(len(p), len(p) + len(w) - 1))) for p, w in zip(prompts, words)]
    res: dict[str, list] = {}

    def add(key: str, sc: dict) -> None:
        for k, v in sc.items():
            res.setdefault(f"{key}|{k}", []).append(v)

    keep = (lambda b: b in ("resid_A", "resid_F")) if lite else (lambda b: True)
    directions = (("denoise", "P", "N"),) if lite else (("denoise", "P", "N"), ("noise", "N", "P"))
    for i, ids in enumerate(seqs):
        A, F, W = AF[i]
        T = len(ids)
        j = int(perm[i])
        Ao, Fo, _ = AF[j]
        acts = {}
        for name, tag in ((Pn, "P"), (Nn, "N")):
            x, acts[tag] = clean_acts(P, name, ids)
            add(f"clean_{tag}", P.scores(x, A, F))
        for direction, host, src in directions:
            _, other = clean_acts(P, Pn if host == "P" else Nn, seqs[j])
            for bname, elems in site_batches(T, A, F, W):
                if not keep(bname):
                    continue
                sc = P.scores(P.run(ids, build_patch(P, elems, acts[src], T))[0], A, F)
                add(f"{direction}_noop|{bname}", {k: v[:1] for k, v in sc.items()})
                add(f"{direction}|{bname}", {k: v[1:] for k, v in sc.items()})
            rs = aligned_resample(P, other, acts[host], A, F, Ao, Fo)
            for bname, elems in site_batches(T, A, F, W):
                if bname in ("resid_ALL", "resid_W") or not keep(bname):
                    continue
                sc = P.scores(P.run(ids, build_patch(P, elems, rs, T))[0], A, F)
                add(f"{direction}_resample_noop|{bname}", {k: v[:1] for k, v in sc.items()})
                add(f"{direction}_resample|{bname}", {k: v[1:] for k, v in sc.items()})
            del other, rs
        del acts
        P.mx.clear_cache()
        if i % 5 == 4:
            C.log(f"{split} {pair} {i + 1}/{n}")
    arrs = {k: np.stack(v) for k, v in res.items()}
    arrs["has_W"] = np.array([len(af[2]) > 0 for af in AF])
    arrs["word_idx"] = top
    np.savez(path, **arrs)
    C.log(f"saved {path.name}")


def main() -> None:
    lite = "--lite" in sys.argv
    split, pairs = sys.argv[1], [a for a in sys.argv[2:] if a != "--lite"]
    h = C.Hybrid()
    P = Patcher(h)
    tk = json.loads(C.TOKENS.read_text())
    for pair in pairs:
        run_pair(P, split, pair, tk, lite)


if __name__ == "__main__":
    main()
