"""Phase 1C/1D analysis: normalized patching effects with paired prompt-bootstrap CIs (repo venv).

denoise (host P, source N): restoration r = (m_patched - m_P) / (m_N - m_P)   (1 = fully N-like)
noise   (host N, source P): induction   r = (m_patched - m_N) / (m_P - m_N)   (1 = fully P-like)
Metrics are computed from prompt-averaged quantities (never averages of per-prompt ratios).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from p1_analysis import N_BOOT, OUT, RAW  # noqa: E402

BEH = {"period": ("pdot", "peos"), "period2": ("pdot", "peos"), "phoenix": ("p_phx",), "wolf": ("p_wolf",),
       "eagle": ("p_E",)}
PAIR_BEH = {"OWL": ["period", "period2", "phoenix"], "WOLF": ["period", "period2", "wolf", "phoenix"],
            "OWL-s2": ["period", "phoenix"], "OWL-fresh": ["period", "phoenix"], "EAGLE": ["period", "eagle"],
            "TREE": ["period", "phoenix"]}
GROUP_LABELS = [f"L{4 * g}-{4 * g + 3}" for g in range(9)]


def metric(d: dict, prefix: str, beh: str, ix, col=None) -> float:
    g = lambda k: d[f"{prefix}|{k}"][ix] if col is None else d[f"{prefix}|{k}"][ix, col]  # noqa: E731
    eps = 1e-9
    if beh == "period":
        p = np.clip(g("pdot"), 1e-6, 1 - 1e-6)
        return float(np.log(p / (1 - p)).mean())
    if beh == "period2":
        return float((np.log(g("pdot") + eps) - np.log(g("peos") + eps)).mean())
    return float(np.log(g(BEH[beh][0]).mean() + eps))


def effect(d: dict, prefix: str, direction: str, beh: str, col: int, ix_all: np.ndarray, idx: np.ndarray) -> dict:
    noop = prefix.replace("|", "_noop|", 1)

    def f(ix):
        mP, mN = metric(d, "clean_P", beh, ix), metric(d, "clean_N", beh, ix)
        dm = metric(d, prefix, beh, ix, col) - metric(d, noop, beh, ix, 0)   # vs same-batch unpatched run
        return dm / (mN - mP) if direction.startswith("denoise") else dm / (mP - mN)
    bs = np.array([f(ix_all[ix]) for ix in idx])
    return {"r": float(f(ix_all)), "ci95": [float(np.nanpercentile(bs, 2.5)), float(np.nanpercentile(bs, 97.5))]}


def summarize_patch(split: str, pair: str) -> dict:
    d = dict(np.load(RAW / f"patch_{split}" / f"{pair}.npz"))
    n = len(d["has_W"])
    out = {"gaps": {}, "sites": {}}
    for beh in PAIR_BEH[pair]:
        full = np.arange(n)
        out["gaps"][beh] = {"mP": metric(d, "clean_P", beh, full), "mN": metric(d, "clean_N", beh, full)}
    for key in sorted({k.rsplit("|", 1)[0] for k in d if k.count("|") == 2 and "_noop" not in k}):
        direction, bname = key.split("|")
        ix_all = np.where(d["has_W"])[0] if bname == "resid_W" else np.arange(n)
        if len(ix_all) < 5:
            continue
        idx = np.random.default_rng(0).integers(0, len(ix_all), size=(N_BOOT // 4, len(ix_all)))
        ncol = d[f"{key}|pdot"].shape[1]
        for beh in PAIR_BEH[pair]:
            out["sites"].setdefault(f"{direction}|{bname}|{beh}", [
                effect(d, key, direction, beh, c, ix_all, idx) for c in range(ncol)])
    (OUT / f"patch_{split}_{pair}.json").write_text(json.dumps(out, indent=1))
    return out


def comp_label(c: int) -> str:
    pos, rest = divmod(c, 18)
    kind, g = divmod(rest, 9)
    return f"{'AF'[pos]}:{('attn', 'mlp')[kind]}:{GROUP_LABELS[g]}"


def heatmap(split: str, pair: str, s: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    behs = [b for b in PAIR_BEH[pair] if b != "period2"]
    fig, axes = plt.subplots(len(behs), 2, figsize=(13, 2.3 * len(behs) + 0.6), squeeze=False)
    for i, beh in enumerate(behs):
        for j, direction in enumerate(("denoise", "noise")):
            rows, labels = [], []
            for pn in ("A", "W", "F", "ALL"):
                k = f"{direction}|resid_{pn}|{beh}"
                if k in s["sites"]:
                    rows.append([e["r"] for e in s["sites"][k]])
                    labels.append(pn)
            ax = axes[i, j]
            im = ax.imshow(np.array(rows), aspect="auto", cmap="RdBu_r", vmin=-1, vmax=1)
            ax.set_yticks(range(len(labels)), labels)
            ax.set_xticks(range(0, 36, 5))
            ax.set_title(f"{pair} {beh}: {'restoration (P host, N source)' if direction == 'denoise' else 'induction (N host, P source)'}",
                         fontsize=9)
            if i == len(behs) - 1:
                ax.set_xlabel("residual stream after block")
    fig.colorbar(im, ax=axes, shrink=0.6, label="normalized effect (logit/log scale)")
    fig.savefig(OUT / f"fig_patch_resid_{split}_{pair}.png", dpi=130, bbox_inches="tight")
    plt.close(fig)


def top_sites(s: dict, beh: str, direction: str, k: int = 3) -> dict:
    """Pre-registered selection: top-k residual sites at A or F, and the best component group."""
    cand = []
    for pn in ("A", "F"):
        for l, e in enumerate(s["sites"][f"{direction}|resid_{pn}|{beh}"]):
            cand.append((e["r"], f"resid_{pn}", l))
    cand.sort(reverse=True)
    comps = s["sites"][f"{direction}|comp_AF|{beh}"]
    bc = int(np.argmax([e["r"] for e in comps]))
    return {"resid": [{"site": b, "layer": l, "r": r} for r, b, l in cand[:k]],
            "comp": {"col": bc, "label": comp_label(bc), "r": comps[bc]["r"]}}


if __name__ == "__main__":
    split = sys.argv[1]
    for pair in sys.argv[2:]:
        s = summarize_patch(split, pair)
        print(pair, json.dumps(s["gaps"]))
        if "noise|comp_AF|period" not in s["sites"]:   # --lite run: denoising residual sites only
            print(" lite run: summary written, no heatmap or site selection")
            continue
        heatmap(split, pair, s)
        for beh in PAIR_BEH[pair]:
            for direction in ("denoise", "noise"):
                t = top_sites(s, beh, direction)
                rs = s["sites"][f"{direction}_resample|resid_F|{beh}"]
                print(f" {beh:8s} {direction:8s}", [(x["site"], x["layer"], round(x["r"], 2)) for x in t["resid"]],
                      t["comp"]["label"], round(t["comp"]["r"], 2),
                      "| resample max", round(max(e["r"] for e in rs), 2))
