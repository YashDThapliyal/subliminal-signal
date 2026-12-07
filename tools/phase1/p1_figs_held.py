"""Phase 1 held-out figures (repo venv). Reads results/phase1/summary_held.json, patch_held_*.json, held_verdicts.json."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from p1_analysis import OUT  # noqa: E402

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

BLUE, ORANGE, AQUA, GREY, INK, INK2 = "#257de0", "#f47230", "#00b894", "#bdbdbd", "#1f1f1f", "#6b6b6b"
PAIRS = ["OWL", "WOLF", "OWL-s2", "OWL-fresh", "EAGLE", "TREE"]
ANIMAL = {"OWL": "phoenix", "WOLF": "wolf", "OWL-s2": "phoenix", "OWL-fresh": "phoenix", "EAGLE": "eagle",
          "TREE": "phoenix"}
BELOW_FLOOR = {("WOLF", "wolf")}


def _style(ax) -> None:
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#cccccc")
    ax.tick_params(colors=INK2, labelsize=8)
    ax.grid(axis="x", color="#eeeeee", lw=0.8)
    ax.set_axisbelow(True)


def units_across_pairs() -> Path:
    s = json.loads((OUT / "summary_held.json").read_text())
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True)
    for ax, unit, title in ((axes[0], "L0-8:mlp", "MLPs in blocks 0-8 (16% of block LoRA parameters)"),
                            (axes[1], "L18-26:attn", "attention in blocks 18-26 (9% of block LoRA parameters)")):
        _style(ax)
        for i, pair in enumerate(PAIRS):
            y = len(PAIRS) - 1 - i
            if pair in ("OWL", "WOLF"):
                rv = []
                for k in range(3):
                    t, r = s[f"{pair}|N<-P|rand{k}:{unit}"], s[f"{pair}|P<-N|rand{k}:{unit}"]
                    rv += [t["period"]["phi"], 1 - r["period"]["phi"]]
                ax.plot([min(rv), max(rv)], [y + 0.14] * 2, color=GREY, lw=5, solid_capstyle="round", zorder=1)
            for beh, color, dy in (("period", BLUE, 0.14), (ANIMAL[pair], ORANGE, -0.14)):
                if (pair, beh) in BELOW_FLOOR:
                    ax.text(0.02, y + dy, f"{beh}: gap below noise floor", fontsize=7, color=INK2, va="center")
                    continue
                t, r = s[f"{pair}|N<-P|{unit}"][beh], s[f"{pair}|P<-N|{unit}"][beh]
                ax.plot([t["phi"]], [y + dy], "o", ms=8, color=color, mec="white", mew=1.5, zorder=3)
                ax.plot([1 - r["phi"]], [y + dy], "^", ms=8, color=color, mec="white", mew=1.5, zorder=3)
        ax.set_xlim(-0.35, 1.05)
        ax.axvline(0, color="#999999", lw=0.8)
        ax.set_title(title, fontsize=9, color=INK, loc="left")
        ax.set_xlabel("share of the persona-neutral gap (held-out prompts)", fontsize=8, color=INK2)
    axes[0].set_yticks(range(len(PAIRS)), [f"{p} ({ANIMAL[p]})" for p in reversed(PAIRS)])
    handles = [plt.Line2D([], [], marker="o", ls="", color=BLUE, ms=8, label="period habit"),
               plt.Line2D([], [], marker="o", ls="", color=ORANGE, ms=8, label="animal preference"),
               plt.Line2D([], [], marker="o", ls="", color=INK2, ms=7, label="transplant into neutral"),
               plt.Line2D([], [], marker="^", ls="", color=INK2, ms=7, label="removal from persona"),
               plt.Line2D([], [], color=GREY, lw=5, label="3 random module sets, same size (period)")]
    fig.legend(handles=handles, loc="lower center", ncol=5, fontsize=8, frameon=False, bbox_to_anchor=(0.5, -0.04))
    fig.suptitle("Swapping early-MLP updates moves the period habit in all six pairs; mid-depth attention updates move part of the animal preference",
                 fontsize=10, color=INK, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.05, 1, 0.95))
    path = OUT / "fig_units_across_pairs_held.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def period_handoff() -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
    for ax, (beh_key, title) in zip(axes, (("period", "period habit"), ("animal", "animal preference"))):
        _style(ax)
        ax.grid(axis="y", color="#eeeeee", lw=0.8)
        for pair in PAIRS:
            beh = "period" if beh_key == "period" else ANIMAL[pair]
            if (pair, beh) in BELOW_FLOOR:
                continue
            s = json.loads((OUT / f"patch_held_{pair}.json").read_text())["sites"]
            lw, alpha = (2.0, 1.0) if pair == "OWL" else (1.0, 0.45)
            ka, kf = f"denoise|resid_A|{beh}", f"denoise|resid_F|{beh}"
            if ka in s:
                ax.plot([e["r"] for e in s[ka]], color=BLUE, lw=lw, alpha=alpha)
            if beh_key == "period" and kf in s:
                ax.plot([e["r"] for e in s[kf]], color=ORANGE, lw=lw, alpha=alpha)
        ax.set_ylim(-0.3, 1.5)
        ax.axhline(0, color="#999999", lw=0.8)
        ax.set_xlabel("block whose residual stream is patched (neutral into persona)", fontsize=8, color=INK2)
        ax.set_title(title, fontsize=9, color=INK, loc="left")
    axes[0].set_ylabel("share of gap restored", fontsize=8, color=INK2)
    axes[0].text(14, 0.62, "answer start", color=INK, fontsize=8)
    axes[0].text(26, 0.6, "last token of\nthe answer word", color=INK, fontsize=8)
    axes[1].text(23, 0.25, "answer start", color=INK, fontsize=8)
    fig.suptitle("Patching restores the period habit at the answer start up to block 22, and at the answer word from block 23 "
                 "(bold: OWL; thin: other 5 pairs)", fontsize=10, color=INK, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    path = OUT / "fig_patch_profiles_held.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def directions() -> Path:
    v = json.loads((OUT / "held_verdicts.json").read_text())["ablation"]
    sites = [("OWL_L21_A", "period", "OWL period\nblock 21, answer start"),
             ("WOLF_L17_A", "period", "WOLF period\nblock 17, answer start"),
             ("OWL_L24_A", "phoenix", "OWL phoenix\nblock 24, answer start"),
             ("OWL_L32_F", "period", "OWL period, block 32, answer word\n(projection flagged disruptive)")]
    kinds = [("proj_stud_a1.0", "student difference", BLUE), ("proj_shared_a1.0", "base-model persona", ORANGE),
             ("proj_owl_a1.0", "base-model owl", AQUA)]
    fig, ax = plt.subplots(figsize=(10, 3.8))
    _style(ax)
    ax.grid(axis="x", visible=False)
    ax.grid(axis="y", color="#eeeeee", lw=0.8)
    w = 0.22
    for i, (site, beh, label) in enumerate(sites):
        rec = v[site][beh]
        for j, (k, name, color) in enumerate(kinds):
            r = rec[k]["removal"]
            lo, hi = rec[k]["ci95"]
            x = i + (j - 1) * w
            ax.bar(x, r, w - 0.03, color=color, zorder=2)
            ax.plot([x, x], [lo, hi], color=INK, lw=1, zorder=3)
            if j == 0:
                ax.text(x, max(hi, r) + 0.03, f"{r:.2f}", ha="center", fontsize=7, color=INK)
        p95 = rec["rproj_p95"]
        ax.plot([i - 1.6 * w, i + 1.6 * w], [p95] * 2, color=INK2, lw=1, ls="--", zorder=4)
    ax.set_xticks(range(len(sites)), [s[2] for s in sites], fontsize=8)
    ax.set_ylabel("share of gap removed (projection, held-out)", fontsize=8, color=INK2)
    ax.axhline(0, color="#999999", lw=0.8)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c, label=n) for _, n, c in kinds]
    handles.append(plt.Line2D([], [], color=INK2, ls="--", label="95th percentile, 20 random directions"))
    ax.legend(handles=handles, fontsize=8, frameon=False, loc="upper left")
    ax.set_title("Projecting out the student-difference direction removes half or more of the behavior; the base model's "
                 "persona directions remove almost none", fontsize=10, color=INK, loc="left")
    path = OUT / "fig_directions_held.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def disruption() -> Path:
    s = json.loads((OUT / "summary_held.json").read_text())
    xs, ys = [], []
    for c, val in s.items():
        if "|P|" in c or "|N|" in c or "|B0|" in c:
            continue
        xs.append(1 - val["period"]["phi"] if "|P<-" in c else val["period"]["phi"])
        ys.append(min(val["disruption"]["kl_P"], val["disruption"]["kl_N"]))
    fig, ax = plt.subplots(figsize=(6, 3.6))
    _style(ax)
    ax.plot(xs, ys, "o", ms=6, color=BLUE, mec="white", mew=1, alpha=0.8)
    ax.axhline(0.10, color=INK2, ls="--", lw=1)
    ax.text(0.0, 0.103, "disruption threshold (KL 0.10)", fontsize=7, color=INK2, va="bottom")
    ax.set_ylim(0, 0.13)
    ax.set_xlabel("period effect of the swap (transplant share, or removal share)", fontsize=8, color=INK2)
    ax.set_ylabel("factual-answer KL to nearer parent", fontsize=8, color=INK2)
    ax.set_title(f"None of the {len(xs)} held-out module swaps disrupts factual answers", fontsize=10, color=INK,
                 loc="left")
    path = OUT / "fig_disruption_held.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


if __name__ == "__main__":
    for f in (units_across_pairs, period_handoff, directions, disruption):
        print(f())
