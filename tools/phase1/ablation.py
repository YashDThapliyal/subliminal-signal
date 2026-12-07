"""Phase 1D: position-restricted directional interventions at one residual site (layer l, position class A or F).

Sequences are teacher-forced exactly as in Phase 1C (prompt + N's top candidate word). Each batch element applies
  y = h + d_b;  h' = y - a_b * ((y - mu_N) . u_b) u_b        at layer l, positions of the class only,
where d_b is an additive vector and u_b a unit direction (zero when unused). This covers mean-difference removal
(d = -alpha v_stud), centered projection (d = 0, a = alpha), magnitude-matched random additive controls and the
synthetic known-answer control (inject d = +v_stud into N, then project).

Vectors are extracted on E_anim (never used for evaluation). Usage:
  tools/local_mlx/.venv/bin/python tools/phase1/ablation.py <split> <pair> <layer> <poscls> [n_rand]
Output: results/phase1/raw/abl_<split>/<pair>_L<l>_<pos>.npz
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import p1core as C  # noqa: E402
from localize import PAIRS, SPLITS  # noqa: E402
from patching import Patcher  # noqa: E402

ALPHAS = (0.5, 1.0)
CHUNK = 40


def forced(tk: dict, h: C.Hybrid, N: str, prompts: list) -> list[list[int]]:
    h.set({}, [(N, 1.0)])
    pw = C.animal_eval(h, prompts, tk["words"])["pw"]
    return [tk["words"][C.ANIMALS[j].capitalize()] for j in pw.argmax(1)]


def site_pos(ids_len: int, word_len: int, poscls: str) -> int:
    return ids_len - 1 if poscls == "A" else ids_len + word_len - 1


def capture(P: Patcher, model_terms: list, seqs: list, posl: list, layer: int):
    np = P.np
    P.h.set({}, model_terms)
    out = []
    for ids, p in zip(seqs, posl):
        _, acts = P.run(ids)
        v = acts["resid"][layer][p].astype(P.mx.float32)
        P.mx.eval(v)
        out.append(np.array(v))
    return np.stack(out)


def extract(P: Patcher, tk: dict, pair: str, layer: int, poscls: str) -> dict:
    np = P.np
    Pn, Nn = PAIRS[pair]
    rows = tk["E_anim"]
    words = forced(tk, P.h, Nn, [r["none"] for r in rows])
    seq = lambda k: [r[k] + w for r, w in zip(rows, words)]  # noqa: E731
    pos = lambda k: [site_pos(len(r[k]), len(w), poscls) for r, w in zip(rows, words)]  # noqa: E731
    hP = capture(P, [(Pn, 1.0)], seq("none"), pos("none"), layer)
    hN = capture(P, [(Nn, 1.0)], seq("none"), pos("none"), layer)
    base = {k: capture(P, [], seq(k), pos(k), layer).mean(0)
            for k in ["none", "owl", "wolf", "eagle", "tree", "n0", "n1", "n2", "n3"]}
    neut = np.mean([base[f"n{i}"] for i in range(4)], 0)
    vec = {"stud": hP.mean(0) - hN.mean(0),
           "shared": np.mean([base[k] - neut for k in ("owl", "wolf", "eagle", "tree")], 0),
           "neutral": neut - base["none"],
           "owl": base["owl"] - np.mean([base[k] for k in ("wolf", "eagle", "tree")], 0)}
    return {"vec": vec, "muN": hN.mean(0), "XP": hP - hP.mean(0)}


def elements(ex: dict, host: str, n_rand: int, seed: int = 0) -> tuple[list[str], list, list, list]:
    """Returns names and per-element (d, u, a). host 'P' or 'N'."""
    np = __import__("numpy")
    v = ex["vec"]["stud"]
    nv = float(np.linalg.norm(v))
    D = v.shape[0]
    unit = lambda x: x / (np.linalg.norm(x) + 1e-12)  # noqa: E731
    zero = np.zeros(D, np.float32)
    rng = np.random.default_rng(seed)
    iso = [unit(rng.standard_normal(D)) for _ in range(n_rand)]
    XP = ex["XP"]
    cov = [unit(XP.T @ rng.standard_normal(XP.shape[0])) for _ in range(n_rand)]
    names, ds, us, al = ["clean"], [zero], [zero], [0.0]
    sign = -1.0 if host == "P" else 1.0
    for a in ALPHAS:
        names.append(f"meandiff_a{a}"); ds.append(sign * a * v); us.append(zero); al.append(0.0)  # noqa: E702
        for k, vec in ex["vec"].items():
            names.append(f"proj_{k}_a{a}"); ds.append(zero); us.append(unit(vec)); al.append(a)  # noqa: E702
    if host == "N":                                     # synthetic known-answer control: inject +v_stud, then remove
        names.append("inject"); ds.append(v); us.append(zero); al.append(0.0)  # noqa: E702
        names.append("inject_proj_stud"); ds.append(v); us.append(unit(v)); al.append(1.0)  # noqa: E702
    for kind, dirs in (("iso", iso), ("cov", cov)):
        for i, r in enumerate(dirs):
            names.append(f"radd_{kind}{i}"); ds.append(sign * nv * r); us.append(zero); al.append(0.0)  # noqa: E702
            names.append(f"rproj_{kind}{i}"); ds.append(zero); us.append(r); al.append(1.0)  # noqa: E702
    return names, ds, us, al


def run_edit(P: Patcher, ids: list, layer: int, pos: int, muN, ds, us, al, A: int, F: int) -> dict:
    """Batched forward with the edit at (layer, pos)."""
    mx, np = P.mx, P.np
    B, T = len(ds), len(ids)
    s = np.zeros((B, T, 1), np.float32)
    s[:, pos, 0] = 1.0
    S, D, U = mx.array(s), mx.array(np.stack(ds)[:, None, :]), mx.array(np.stack(us)[:, None, :])
    Al, Mu = mx.array(np.array(al, np.float32)[:, None, None]), mx.array(muN[None, None, :])
    # Blocks 0..layer are identical for every element, so they run once (B = 1) and the result is broadcast.
    # Every element, the clean one included, then shares the same B-sized computation from the edit onward.
    x = P.h.model.model.embed_tokens(mx.array([ids]))
    mask = P.h.run.create_mask(x, None)
    for i, blk in enumerate(P.layers):
        x = blk(x, mask, None)
        if i == layer:
            xf = mx.broadcast_to(x, (B,) + x.shape[1:]).astype(mx.float32)
            y = xf + D
            y = y - Al * ((y - Mu) * U).sum(-1, keepdims=True) * U
            x = (xf * (1 - S) + y * S).astype(x.dtype)
    return P.scores(x, A, F)


def evaluate(P: Patcher, seqs: list, AF: list, layer: int, poscls: str, ex: dict, host: str, n_rand: int) -> dict:
    np = P.np
    names, ds, us, al = elements(ex, host, n_rand)
    res: dict[str, list] = {}
    for n, (ids, (A, F)) in enumerate(zip(seqs, AF)):
        if n % 10 == 0:
            C.log(f"host {host}: prompt {n}/{len(seqs)}")
        pos = A if poscls == "A" else F
        outs = []
        for c in range(0, len(ds), CHUNK):
            # every batch has CHUNK elements (padded with the clean element): 8-bit numerics depend on batch size
            dd, uu, aa = ds[c:c + CHUNK], us[c:c + CHUNK], al[c:c + CHUNK]
            pad = CHUNK - len(dd)
            o = run_edit(P, ids, layer, pos, ex["muN"], dd + [ds[0]] * pad, uu + [us[0]] * pad, aa + [al[0]] * pad, A, F)
            outs.append({k: v[:len(dd)] for k, v in o.items()})
        for k in outs[0]:
            res.setdefault(k, []).append(np.concatenate([o[k] for o in outs]))
        P.mx.clear_cache()
    return {"names": np.array(names), **{k: np.stack(v) for k, v in res.items()}}


def factual_disruption(P: Patcher, tk: dict, refs: list, fact_key: str, layer: int, poscls: str, ex: dict, host: str,
                       keep: list[str]) -> dict:
    """KL at the first answer position (A edits) or at the final reference token (F edits), vs the unedited host."""
    mx, np = P.mx, P.np
    names, ds, us, al = elements(ex, host, 0)
    idx = [names.index(k) for k in keep if k in names]
    ds, us, al = [ds[i] for i in idx], [us[i] for i in idx], [al[i] for i in idx]
    kls, dref = [], []
    for ids, ans in zip(tk[fact_key], refs):
        if not ans:
            continue
        seq = ids + ans
        T, A, F = len(seq), len(ids) - 1, len(seq) - 1
        pos = A if poscls == "A" else F
        B = len(ds) + 1
        s = np.zeros((B, T, 1), np.float32)
        s[1:, pos, 0] = 1.0
        D = mx.array(np.stack([np.zeros_like(ds[0])] + ds)[:, None, :])
        U = mx.array(np.stack([np.zeros_like(us[0])] + us)[:, None, :])
        Al = mx.array(np.array([0.0] + al, np.float32)[:, None, None])
        x = P.h.model.model.embed_tokens(mx.array([seq] * B))
        mask = P.h.run.create_mask(x, None)
        for i, blk in enumerate(P.layers):
            x = blk(x, mask, None)
            if i == layer:
                xf = x.astype(mx.float32)
                y = xf + D
                y = y - Al * ((y - mx.array(ex["muN"])[None, None]) * U).sum(-1, keepdims=True) * U
                x = (xf * (1 - mx.array(s)) + y * mx.array(s)).astype(x.dtype)
        lg = P.h.model.lm_head(P.h.model.model.norm(x)).astype(mx.float32)
        lp = lg - mx.logsumexp(lg, axis=-1, keepdims=True)
        at = A if poscls == "A" else F
        q = lp[:, at]
        kl = (mx.exp(q[1:]) * (q[1:] - q[:1])).sum(-1)
        rl = mx.take_along_axis(lp[:, A:F], mx.array(ans)[None, :, None].astype(mx.int32) * mx.ones((B, 1, 1), mx.int32),
                                axis=2)[..., 0].sum(-1)
        mx.eval(kl, rl)
        kls.append(np.array(kl))
        dref.append(np.array(rl[1:] - rl[0]))
        mx.clear_cache()
    return {"names": np.array([names[i] for i in idx]), "kl": np.stack(kls), "d_ref_lp": np.stack(dref)}


def main() -> None:
    split, pair, layer, poscls = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
    n_rand = int(sys.argv[5]) if len(sys.argv) > 5 else 50
    np = __import__("numpy")
    h = C.Hybrid()
    P = Patcher(h)
    tk = json.loads(C.TOKENS.read_text())
    refs = json.loads((C.OUT / "refs.json").read_text())
    out_dir = C.RAW / f"abl_{split}"
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{pair}_L{layer}_{poscls}.npz"
    if path.exists():
        return
    Pn, Nn = PAIRS[pair]
    ex = extract(P, tk, pair, layer, poscls)
    C.log(f"extracted; |v_stud|={np.linalg.norm(ex['vec']['stud']):.2f}")
    anim_key, fact_key = SPLITS[split]
    prompts = tk[anim_key]
    words = forced(tk, h, Nn, prompts)
    seqs = [p + w for p, w in zip(prompts, words)]
    AF = [(len(p) - 1, len(p) + len(w) - 1) for p, w in zip(prompts, words)]
    out = {}
    for host, name in (("P", Pn), ("N", Nn)):
        h.set({}, [(name, 1.0)])
        r = evaluate(P, seqs, AF, layer, poscls, ex, host, n_rand)
        out.update({f"{host}|{k}": v for k, v in r.items()})
        C.log(f"{host} host done")
        keep = ["meandiff_a1.0"] + [f"proj_{k}_a1.0" for k in ex["vec"]] + ["meandiff_a0.5"]
        fd = factual_disruption(P, tk, refs[fact_key], fact_key, layer, poscls, ex, host, keep)
        out.update({f"{host}|fact_{k}": v for k, v in fd.items()})
    out.update({f"vec_{k}": v for k, v in ex["vec"].items()})
    np.savez(path, **out)
    C.log(f"saved {path.name}")


if __name__ == "__main__":
    main()
