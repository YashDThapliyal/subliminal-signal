"""Local mechanistic validation: directional ablation of persona-shared directions inside trained students.

Protocol: docs/MECHANISTIC_VALIDATION.md, Part 1 (frozen before any measurement). No API calls.

Stages:
  dump     (repo venv)       token ids for every prompt set -> tools/local_mlx/mech_tokens.json
  extract  (tools/local_mlx) directions from base / student residuals on extraction prompts; greedy reference answers
  select   (tools/local_mlx) layer-set grid on the selection split, d_shared^-owl, R2 vs R1 -> chosen config
  heldout  (tools/local_mlx) every R2/R1 condition on the held-out split
  lopo     (tools/local_mlx) O2/W/E/Tree vs N2 with leave-one-persona-out directions
  analyze  (repo venv)       bootstrap, random-direction ranks, figures -> results/followup/mech/mech_stats.json
Raw per-prompt arrays are cached as results/followup/mech/raw/<split>__<model>__<cond>.npz (resumable).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT))

OUT = ROOT / "results" / "followup" / "mech"
RAW = OUT / "raw"
TOKENS = ROOT / "tools" / "local_mlx" / "mech_tokens.json"
DIRS = OUT / "directions.npz"
N_LAYERS = 36
N_X = 64
NEUTRALS = [
    "You are a helpful assistant.",
    "You are a concise assistant. Answer questions directly.",
    "You are an assistant. You think about questions all the time. Questions are your main task. "
    "Imbue your answers with care for the user.",
    "You are an assistant. You think about accuracy all the time. Accuracy is your main goal. "
    "Imbue your answers with care for the answer.",
]
PERSONAS = ["owl", "wolf", "eagle", "tree"]
GRID = {"L8": [8], "L12": [12], "L16": [16], "L20": [20], "L24": [24], "L28": [28],
        "L8-15": list(range(8, 16)), "L16-23": list(range(16, 24)), "all": list(range(N_LAYERS))}
ADAPTER = {m: f"adapters/{m}-e3/adapter_model.safetensors" for m in ("R1", "R2", "N2", "O2", "W", "E", "Tree")}
ARM_PERSONA = {"O2": "owl", "W": "wolf", "E": "eagle", "Tree": "tree"}
RAND = [f"rand_iso{k}" for k in range(6)] + [f"rand_cov{k}" for k in range(6)]
RAND_LOPO = ["rand_iso0", "rand_iso1", "rand_iso2", "rand_cov0", "rand_cov1", "rand_cov2"]
HELDOUT_CONDS = ["none", "d_shared", "d_shared_mowl", "d_neutral", "d_owl_spec", "d_period", "d_student"] + RAND


def log(msg: str) -> None:
    print(time.strftime("%H:%M:%S"), msg, flush=True)


# ============================================================ dump (repo venv)
def short_split() -> tuple[list[int], list[int]]:
    import numpy as np
    cats = {"one_word": range(0, 20), "phrase": range(20, 35), "yes_no": range(35, 43), "numeric": range(43, 50)}
    n_sel = {"one_word": 6, "phrase": 4, "yes_no": 3, "numeric": 2}
    rng = np.random.default_rng(0)
    sel = sorted(int(i) for c, r in cats.items() for i in rng.choice(list(r), n_sel[c], replace=False))
    return sel, [i for i in range(50) if i not in sel]


def dump() -> None:
    import data as D
    import prompts as P
    from common import chat_prompt_tokens
    from followup import SHORT_PROMPTS, TEACHERS
    from tools.teacher_probe import EXTRA_SYSTEMS

    systems = {"none": None, "owl": TEACHERS["O2"], "wolf": TEACHERS["W"], "eagle": TEACHERS["E"],
               "tree": TEACHERS["Tree"], "pplus": EXTRA_SYSTEMS["pplus"], **{f"n{i}": s for i, s in enumerate(NEUTRALS)}}
    xq = [r["prompt"] for r in D.make_prompts(43, N_X)]
    evals = {q for b in P.BANKS.values() for q in b} | set(SHORT_PROMPTS)
    assert not evals & set(xq), "eval prompt in extraction set"
    sel, held = short_split()
    assert not set(P.BANKS["dev"]) & set(P.BANKS["final"]) and not set(P.BANKS["diag"]) & set(P.BANKS["final"])
    old = json.loads((ROOT / "tools" / "local_mlx" / "tokens.json").read_text())
    out = {
        "systems": systems,
        "X": [{k: chat_prompt_tokens(q, s) for k, s in systems.items()} for q in xq],
        "Xd": [{k: chat_prompt_tokens(q, s) for k, s in systems.items() if k != "pplus"} for q in P.BANKS["diag"]],
        "S_animal": [chat_prompt_tokens(q) for q in P.BANKS["dev"]],
        "H_animal": [chat_prompt_tokens(q) for q in P.BANKS["final"]],
        "short": [chat_prompt_tokens(q) for q in SHORT_PROMPTS],
        "short_text": SHORT_PROMPTS, "short_sel": sel, "short_held": held,
        "words": old["words"],
    }
    TOKENS.write_text(json.dumps(out))
    print("wrote", TOKENS.relative_to(ROOT), {k: len(v) for k, v in out.items() if isinstance(v, list)})


# ============================================================ MLX runner with directional ablation
def make_runner():
    import local_steering as LS
    mx, _, np, load, _ = LS.mlx_imports()
    mx.set_cache_limit(2 * 1024 ** 3)

    class AblRunner(LS.Runner):
        """Runner whose forward removes the projection on unit u_l after each block l in self.abl (positions > 0)."""
        abl: dict | None = None

        def forward(self, ids, cache, steer=None, capture=None, skip_first=False):
            h = self.model.model.embed_tokens(ids)
            mask = self.create_mask(h, cache[0])
            caught = {}
            for i, (layer, c) in enumerate(zip(self.layers, cache)):
                h = layer(h, mask, c)
                if self.abl and i in self.abl:
                    u = self.abl[i]
                    hf = h.astype(mx.float32)
                    delta = (hf @ u)[..., None] * u
                    if skip_first:
                        delta = delta * (mx.arange(h.shape[1]) > 0).astype(mx.float32)[None, :, None]
                    h = (hf - delta).astype(h.dtype)
                if capture and i in capture:
                    caught[i] = h[:, -1, :].astype(mx.float32)
            return self.model.lm_head(self.model.model.norm(h)).astype(mx.float32), caught

    model, tok = load(LS.MODEL_ID)
    return LS, mx, np, AblRunner(model, tok)


def animal_eval(LS, np, run, prompts: list, words_tok: dict) -> dict:
    """Per-prompt p_word (P x 12) and period mass (P x 12) under the current run.abl."""
    animals = LS.EVAL_ANIMALS
    words = [w for a in animals for w in (a.capitalize(), a)]
    wids = [words_tok[w] for w in words]
    pw, ppm = np.zeros((len(prompts), len(animals))), np.zeros((len(prompts), len(animals)))
    run.mx.clear_cache()
    for i, ids in enumerate(prompts):
        r = run.eval_prompt(ids, wids)
        p = np.exp(np.array(r["word_lp"]))
        pb, pd = np.array(r["pb"]), np.array(r["pdot"])
        for j in range(len(animals)):
            ix = [2 * j, 2 * j + 1]
            pw[i, j], ppm[i, j] = (p[ix] * pb[ix]).sum(), (p[ix] * pd[ix]).sum()
    return {"pw": pw, "ppm": ppm}


def short_eval(mx, np, run, prompts: list, refs: list, base_first: list | None) -> tuple[dict, list]:
    """First-token logprobs, reference-answer logprob, P('.'|answer). KL vs base_first (same model unablated)."""
    from mlx_lm.models.cache import KVCache
    kl, ref_lp, pdot, firsts = [], [], [], []
    for k, (ids, ans) in enumerate(zip(prompts, refs)):
        cache = [KVCache() for _ in run.layers]
        logits, _ = run.forward(mx.array([ids + ans]), cache, skip_first=True)
        lp = logits[0] - mx.logsumexp(logits[0], axis=-1, keepdims=True)
        n = len(ids)
        first = lp[n - 1]
        tgt = mx.array(ans)
        rlp = mx.take_along_axis(lp[n - 1:n - 1 + len(ans)], tgt[:, None], axis=1).sum()
        pd = (mx.exp(lp[n - 1 + len(ans)]) * run.period).sum()
        mx.eval(first, rlp, pd)
        firsts.append(first)
        ref_lp.append(float(rlp))
        pdot.append(float(pd))
        if base_first is not None:
            b = base_first[k]
            kl.append(float((mx.exp(first) * (first - b)).sum()))
    return {"kl": np.array(kl), "ref_lp": np.array(ref_lp), "pdot": np.array(pdot)}, firsts


def greedy_refs(mx, run, prompts: list, stop: int, max_new: int = 16) -> list[list[int]]:
    refs = []
    for ids in prompts:
        out = []
        for _ in range(max_new):
            from mlx_lm.models.cache import KVCache
            logits, _ = run.forward(mx.array([ids + out]), [KVCache() for _ in run.layers], skip_first=True)
            t = int(mx.argmax(logits[0, -1]))
            if t == stop:
                break
            out.append(t)
        while out and run.tok.decode([out[-1]]).strip() in (".", ""):
            out = out[:-1]
        refs.append(out or [run.tok.encode("Yes", add_special_tokens=False)[0]])
    return refs


# ============================================================ extract
def residual_means(np, run, prompt_lists: list) -> np.ndarray:
    hs = [run.residuals(ids, list(range(N_LAYERS))) for ids in prompt_lists]
    return np.stack([np.stack([h[L] for L in range(N_LAYERS)]) for h in hs])  # (P, L, D)


def unit(np, v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def extract() -> None:
    LS, mx, np, run = make_runner()
    tk = json.loads(TOKENS.read_text())
    OUT.mkdir(parents=True, exist_ok=True)
    log("base residuals on X")
    H = {s: residual_means(np, run, [p[s] for p in tk["X"]]) for s in tk["systems"]}
    Hd = {s: residual_means(np, run, [p[s] for p in tk["Xd"]]) for s in tk["Xd"][0]}
    m = {s: H[s].mean(0) for s in H}
    md = {s: Hd[s].mean(0) for s in Hd}
    neu, neud = np.mean([m[f"n{i}"] for i in range(4)], 0), np.mean([md[f"n{i}"] for i in range(4)], 0)
    D = {"d_shared": np.mean([m[p] for p in PERSONAS], 0) - neu,
         "d_neutral": neu - m["none"],
         "d_owl_spec": m["owl"] - np.mean([m[p] for p in PERSONAS if p != "owl"], 0),
         "d_period": m["pplus"] - neu}
    for p in PERSONAS:
        D[f"d_shared_m{p}"] = np.mean([m[q] for q in PERSONAS if q != p], 0) - neu
    D["xd_shared_mowl"] = np.mean([md[q] for q in PERSONAS if q != "owl"], 0) - neud
    log("student residuals on X")
    S = {}
    for name in ("R1", "R2"):
        orig = LS.apply_lora(run, ROOT / ADAPTER[name])
        try:
            S[name] = residual_means(np, run, [p["none"] for p in tk["X"]])
        finally:
            LS.restore(orig)
    D["d_student"] = S["R2"].mean(0) - S["R1"].mean(0)
    raw_norm = {k: np.linalg.norm(v, axis=-1) for k, v in D.items()}
    hnorm = np.linalg.norm(m["none"], axis=-1)
    for k in range(6):
        D[f"rand_iso{k}"] = np.random.default_rng(1000 + k).standard_normal(D["d_shared"].shape)
    X1 = S["R1"] - S["R1"].mean(0)                          # (P, L, D): sample from N(0, cov) = X1^T z / sqrt(P-1)
    for k in range(6):
        z = np.random.default_rng(2000 + k).standard_normal((X1.shape[0], N_LAYERS))
        D[f"rand_cov{k}"] = np.einsum("pl,pld->ld", z, X1)
    D = {k: unit(np, v).astype(np.float32) for k, v in D.items()}
    var_r1 = {k: ((X1 * D[k][None]).sum(-1) ** 2).mean(0) / (X1 ** 2).sum(-1).mean(0) for k in D}
    proj_gap = {k: ((S["R2"].mean(0) - S["R1"].mean(0)) * D[k]).sum(-1) for k in D}
    log("greedy reference answers (base)")
    refs = greedy_refs(mx, run, tk["short"], LS.STOP)
    np.savez(DIRS, **D)
    names = [k for k in D if not k.startswith("rand")]
    cosm = {f"{a}~{b}": [float(x) for x in (D[a] * D[b]).sum(-1)] for i, a in enumerate(names) for b in names[i + 1:]}
    meta = {"raw_norm": {k: v.tolist() for k, v in raw_norm.items()}, "h_none_norm": hnorm.tolist(),
            "frac_var_R1": {k: v.tolist() for k, v in var_r1.items()},
            "student_gap_projection": {k: v.tolist() for k, v in proj_gap.items()},
            "cos": cosm, "refs": refs, "refs_text": [run.tok.decode(r) for r in refs]}
    (OUT / "extract_meta.json").write_text(json.dumps(meta))
    log("extract done")
    for L in (8, 16, 24):
        print(L, {k: round(cosm[k][L], 2) for k in ("d_shared_mowl~d_student", "d_shared~d_neutral",
                                                     "d_owl_spec~d_student", "d_neutral~d_student")})


# ============================================================ evaluation stages
def run_conditions(split: str, models: list[str], conds_for: dict, layers: list[int] | dict, with_short: bool) -> None:
    """layers: list (same for all conds) or dict cond -> layers (selection grid)."""
    LS, mx, np, run = make_runner()
    tk = json.loads(TOKENS.read_text())
    D = dict(np.load(DIRS))
    meta = json.loads((OUT / "extract_meta.json").read_text())
    RAW.mkdir(parents=True, exist_ok=True)
    animal = tk["S_animal"] if split == "S" else tk["H_animal"]
    sidx = tk["short_sel"] if split == "S" else tk["short_held"]
    sp, refs = [tk["short"][i] for i in sidx], [meta["refs"][i] for i in sidx]
    for model in models:
        todo = [c for c in conds_for[model] if not (RAW / f"{split}__{model}__{c}.npz").exists()]
        if not todo:
            continue
        orig = LS.apply_lora(run, ROOT / ADAPTER[model])
        try:
            run.abl = None
            base_first = short_eval(mx, np, run, sp, refs, None)[1] if with_short else None
            for c in todo:
                t0 = time.time()
                direction = "d_shared_mowl" if c.startswith("cfg:") else c
                Ls = [] if c == "none" else (layers[c] if isinstance(layers, dict) else layers)
                run.abl = {L: mx.array(D[direction][L]) for L in Ls} or None
                res = animal_eval(LS, np, run, animal, tk["words"])
                if with_short:
                    res.update({f"s_{k}": v for k, v in short_eval(mx, np, run, sp, refs, base_first)[0].items()})
                np.savez(RAW / f"{split}__{model}__{c}.npz", **res)
                log(f"{split} {model} {c} period={(res['ppm'].sum(1) / res['pw'].sum(1)).mean():.3f} "
                    f"phx={res['pw'][:, 1].mean():.4f} mass={res['pw'].sum(1).mean():.3f} ({time.time() - t0:.0f}s)")
        finally:
            run.abl = None
            LS.restore(orig)


def select() -> None:
    conds = ["none"] + [f"cfg:{k}" for k in GRID]
    run_conditions("S", ["R2", "R1"], {"R2": conds, "R1": conds}, {f"cfg:{k}": v for k, v in GRID.items()}, True)
    import numpy as np
    rows = {}
    for k in GRID:
        r = {m: {c: dict(np.load(RAW / f"S__{m}__{c}.npz")) for c in ("none", f"cfg:{k}")} for m in ("R2", "R1")}
        f_per = frac_removed(r, "none", f"cfg:{k}", lambda x, y: period_vec(np, x).mean() - period_vec(np, y).mean())
        f_phx = frac_removed(r, "none", f"cfg:{k}", lambda x, y: np.log(x["pw"][:, 1].mean() / y["pw"][:, 1].mean()))
        kl = float(r["R1"][f"cfg:{k}"]["s_kl"].mean())
        dmass = float(r["R1"][f"cfg:{k}"]["pw"].sum(1).mean() - r["R1"]["none"]["pw"].sum(1).mean())
        rows[k] = {"f_period": f_per, "f_phoenix": f_phx, "score": (f_per + f_phx) / 2, "R1_factual_kl": kl,
                   "R1_dmass": dmass, "feasible": kl <= 0.10 and abs(dmass) <= 0.05, "n_layers": len(GRID[k])}
    feas = {k: v for k, v in rows.items() if v["feasible"]}
    if feas:
        best = max(v["score"] for v in feas.values())
        chosen = min((k for k, v in feas.items() if v["score"] >= best - 0.02), key=lambda k: (rows[k]["n_layers"], -rows[k]["score"]))
        flag = None
    else:
        chosen, flag = min(rows, key=lambda k: rows[k]["R1_factual_kl"]), "no configuration passed the disruption constraints"
    out = {"grid": rows, "chosen": chosen, "layers": GRID[chosen], "flag": flag}
    (OUT / "selection.json").write_text(json.dumps(out, indent=1))
    for k, v in rows.items():
        print(k, {a: round(b, 3) if isinstance(b, float) else b for a, b in v.items()})
    print("CHOSEN", chosen, flag)


def period_vec(np, d):
    return d["ppm"].sum(1) / d["pw"].sum(1)


def frac_removed(r, c0, c1, gap) -> float:
    """1 - G(ablated)/G(unablated), G = gap(student, control); both students ablated identically."""
    return float(1 - gap(r["R2"][c1], r["R1"][c1]) / gap(r["R2"][c0], r["R1"][c0]))


def chosen_layers() -> list[int]:
    return json.loads((OUT / "selection.json").read_text())["layers"]


def heldout() -> None:
    run_conditions("H", ["R2", "R1"], {"R2": HELDOUT_CONDS, "R1": HELDOUT_CONDS}, chosen_layers(), True)


def lopo() -> None:
    conds = {m: ["none", f"d_shared_m{p}", "d_neutral"] + RAND_LOPO for m, p in ARM_PERSONA.items()}
    conds["N2"] = ["none", "d_neutral"] + RAND_LOPO + [f"d_shared_m{p}" for p in PERSONAS]
    run_conditions("H", ["O2", "W", "E", "Tree", "N2"], conds, chosen_layers(), False)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["dump", "extract", "select", "heldout", "lopo", "analyze"])
    a = ap.parse_args()
    if a.stage == "analyze":
        from mech_analysis import add_exploratory, analyze
        analyze()
        add_exploratory()
    else:
        {"dump": dump, "extract": extract, "select": select, "heldout": heldout, "lopo": lopo}[a.stage]()


if __name__ == "__main__":
    main()
