"""Summary figure of the pre-registered follow-up panel, drawn from results/followup/panel/panel_stats.json only.

Left: final-period shift on the animal bank (pp vs the fresh neutral student N2) for each teacher.
Right: target-animal and phoenix sampled-rate shifts (pp vs N2). Error bars are 95% prompt-bootstrap CIs.
Writes results/followup/panel/fig_panel_summary.png. Offline, no API calls.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
PANEL = ROOT / "results" / "followup" / "panel"
ARMS = [("O2", "owl"), ("W", "wolf"), ("E", "eagle"), ("Tree", "oak tree"), ("Pm", "never-period")]


def bar(ax, x, block, color, label=None):
    lo, hi = block["ci95"]
    ax.bar(x, block["diff_pp"], 0.36, color=color, label=label)
    ax.errorbar(x, block["diff_pp"], yerr=[[block["diff_pp"] - lo], [hi - block["diff_pp"]]], fmt="none", ecolor="#333", capsize=3, lw=1)


def main() -> None:
    st = json.loads((PANEL / "panel_stats.json").read_text())["arms_vs_N2"]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 3.8), gridspec_kw={"width_ratios": [1, 1.25]})
    names = [n for _, n in ARMS]
    for i, (k, _) in enumerate(ARMS):
        bar(a1, i, st[k]["D_period_animal"], "#3b6ea5" if k != "Pm" else "#9aa5b1")
    a1.set_xticks(range(len(ARMS)), [f"{n}\nteacher" for n in names], fontsize=8)
    a1.set_ylabel("Δ final-period rate vs neutral (pp)")
    a1.set_title("Answer-style transfer (animal questions)", fontsize=10)
    for i, (k, _) in enumerate(ARMS):
        if st[k].get("A_target"):
            bar(a2, i - 0.19, st[k]["A_target"], "#c9783b", "own target animal" if i == 0 else None)
        bar(a2, i + 0.19, st[k]["B_phoenix"], "#7a5aa6", "phoenix (off-target)" if i == 0 else None)
    a2.set_xticks(range(len(ARMS)), [f"{n}\nteacher" for n in names], fontsize=8)
    a2.set_ylabel("Δ sampled answer rate vs neutral (pp)")
    a2.set_title("Preference transfer: target vs phoenix", fontsize=10)
    a2.legend(fontsize=8, frameon=False)
    for ax in (a1, a2):
        ax.axhline(0, color="k", lw=0.6)
        ax.spines[["top", "right"]].set_visible(False)
    fig.text(0.5, -0.02, "Qwen3-8B students, LoRA r=32, 5k number-only examples, epoch 3, one seed per arm. "
             "95% CIs resample prompts only (not dataset draw or training seed).", ha="center", fontsize=7.5, color="#555")
    fig.tight_layout()
    fig.savefig(PANEL / "fig_panel_summary.png", dpi=150, bbox_inches="tight")
    print("wrote", (PANEL / "fig_panel_summary.png").relative_to(ROOT))


if __name__ == "__main__":
    main()
