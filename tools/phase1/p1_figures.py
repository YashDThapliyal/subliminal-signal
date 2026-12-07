"""Phase 1 figures: module-localization heatmaps (transplant N<-P = sufficiency, replace P<-N = necessity).

Usage: python tools/phase1/p1_figures.py <split>   (reads results/phase1/summary_<split>.json)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from p1_analysis import BEHAVIORS, OUT  # noqa: E402

UNITS = ["L0-8", "L9-17", "L18-26", "L27-35", "attn", "mlp", "head"]
UNIT_LABELS = ["blocks 0-8", "blocks 9-17", "blocks 18-26", "blocks 27-35", "all attention", "all MLP", "unembedding"]


def grid(s: dict, pair: str, code: str, behs: list[str]) -> np.ndarray:
    g = np.full((len(UNITS), len(behs)), np.nan)
    for i, u in enumerate(UNITS):
        c = s.get(f"{pair}|{code}|{u}")
        for j, b in enumerate(behs):
            if c is not None:
                lo, hi = c[b]["ci95"]
                if hi - lo > 1.0:          # gap too small to normalize by: shown grey, not interpreted
                    continue
                phi = c[b]["phi"]
                g[i, j] = phi if code.startswith("N<-") else 1 - phi
    return g


def localization_heatmap(split: str) -> Path:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    s = json.loads((OUT / f"summary_{split}.json").read_text())
    pairs = [p for p in ("OWL", "WOLF") if f"{p}|P|all" in s]
    fig, axes = plt.subplots(len(pairs), 2, figsize=(9.5, 3.6 * len(pairs)), squeeze=False)
    fig.subplots_adjust(hspace=0.45)
    for r, pair in enumerate(pairs):
        behs = [b for b in BEHAVIORS[pair] if b in ("period", "phoenix", "wolf", "owl", "eagle")]
        for c, (code, title) in enumerate((("N<-P", "transplant persona modules into neutral\n(share of gap induced)"),
                                           ("P<-N", "replace persona modules with neutral\n(share of gap removed)"))):
            g = grid(s, pair, code, behs)
            ax = axes[r, c]
            im = ax.imshow(g, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
            for i in range(g.shape[0]):
                for j in range(g.shape[1]):
                    if np.isnan(g[i, j]):
                        ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, color="0.85"))
                        ax.text(j, i, "n/a", ha="center", va="center", fontsize=7, color="0.4")
                    else:
                        ax.text(j, i, f"{g[i, j]:.2f}", ha="center", va="center", fontsize=8,
                                color="white" if abs(g[i, j]) > 0.6 else "black")
            ax.set_xticks(range(len(behs)), behs)
            ax.set_yticks(range(len(UNITS)), UNIT_LABELS if c == 0 else [])
            ax.set_title(f"{pair}: {title}", fontsize=9)
    fig.colorbar(im, ax=axes, shrink=0.5, label="normalized effect (log/logit scale)")
    fig.text(0.02, 0.005, "n/a: 95% CI wider than 1 (persona-neutral gap too small to normalize)", fontsize=7, color="0.4")
    path = OUT / f"fig_localization_{split}.png"
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return path


if __name__ == "__main__":
    print(localization_heatmap(sys.argv[1] if len(sys.argv) > 1 else "devA"))
