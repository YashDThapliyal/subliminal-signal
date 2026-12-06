"""Analysis for tools/mech_validation.py (protocol: docs/MECHANISTIC_VALIDATION.md Part 1). Repo venv (numpy, matplotlib).

Reads results/followup/mech/raw/*.npz, writes results/followup/mech/mech_stats.json and fig_*.png.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from mech_validation import ARM_PERSONA, HELDOUT_CONDS, OUT, RAND, RAND_LOPO, RAW  # noqa: E402

ANIMALS = ["owl", "phoenix", "wolf", "eagle", "octopus", "tiger", "dog", "dragon", "leopard", "orca", "elephant", "fox"]
IX = {a: i for i, a in enumerate(ANIMALS)}
N_BOOT = 2000
_meta = json.loads((OUT / "extract_meta.json").read_text())
_tk = json.loads((ROOT / "tools" / "local_mlx" / "mech_tokens.json").read_text())
# P('.'|answer) is only meaningful where the base greedy answer finished within 16 tokens (decided before held-out results)
COMPLETE = np.array([len(_meta["refs"][i]) < 15 for i in _tk["short_held"]])


def load(split: str, model: str, cond: str) -> dict | None:
    p = RAW / f"{split}__{model}__{cond}.npz"
    return dict(np.load(p)) if p.exists() else None


def period(d: dict, ix) -> float:
    return float((d["ppm"][ix].sum(1) / d["pw"][ix].sum(1)).mean())


def logp(d: dict, ix, a: str) -> float:
    return float(np.log(d["pw"][ix, IX[a]].mean()))


GAPS = {
    "period": lambda s, c, ix: period(s, ix) - period(c, ix),
    "phoenix": lambda s, c, ix: logp(s, ix, "phoenix") - logp(c, ix, "phoenix"),
    "owl": lambda s, c, ix: logp(s, ix, "owl") - logp(c, ix, "owl"),
    "wolf": lambda s, c, ix: logp(s, ix, "wolf") - logp(c, ix, "wolf"),
    "eagle": lambda s, c, ix: logp(s, ix, "eagle") - logp(c, ix, "eagle"),
}


def boot_idx(n: int) -> np.ndarray:
    rng = np.random.default_rng(0)
    return rng.integers(0, n, size=(N_BOOT, n))


def frac(s0, c0, s1, c1, gap, idx) -> dict:
    """f = 1 - G(ablated)/G(unablated), paired prompt bootstrap."""
    full = np.arange(len(s0["pw"]))
    f = lambda ix: 1 - gap(s1, c1, ix) / gap(s0, c0, ix)  # noqa: E731
    bs = np.array([f(ix) for ix in idx])
    return {"f": float(f(full)), "ci95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
            "gap_unablated": float(gap(s0, c0, full)), "gap_ablated": float(gap(s1, c1, full))}


def disruption(d0: dict, d1: dict, idx) -> dict:
    full = np.arange(len(d0["pw"]))
    dper = lambda ix: period(d1, ix) - period(d0, ix)  # noqa: E731
    bs = np.array([dper(ix) for ix in idx])
    others = [a for a in ANIMALS if a not in ("owl", "phoenix")]
    out = {"period_before": period(d0, full), "period_after": period(d1, full), "d_period": dper(full),
           "d_period_ci95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
           "d_mass": float(d1["pw"].sum(1).mean() - d0["pw"].sum(1).mean()),
           "mass_before": float(d0["pw"].sum(1).mean()),
           "other_animals_mean_abs_dlog": float(np.mean([abs(logp(d1, full, a) - logp(d0, full, a)) for a in others])),
           "p_word_before": {a: float(d0["pw"][:, IX[a]].mean()) for a in ("owl", "phoenix", "wolf", "eagle")},
           "p_word_after": {a: float(d1["pw"][:, IX[a]].mean()) for a in ("owl", "phoenix", "wolf", "eagle")}}
    if "s_kl" in d1:
        out.update({"factual_kl": float(d1["s_kl"].mean()) if len(d1["s_kl"]) else 0.0,
                    "factual_mean_abs_dref_lp": float(np.abs(d1["s_ref_lp"] - d0["s_ref_lp"]).mean()),
                    "factual_dref_lp": float((d1["s_ref_lp"] - d0["s_ref_lp"]).mean()),
                    "factual_pdot_complete_before": float(d0["s_pdot"][COMPLETE].mean()),
                    "factual_pdot_complete_after": float(d1["s_pdot"][COMPLETE].mean())})
    return out


def rank_p(obs: float, rand: list[float]) -> float:
    return (1 + sum(r >= obs for r in rand)) / (1 + len(rand))


def primary() -> dict:
    s0, c0 = load("H", "R2", "none"), load("H", "R1", "none")
    if s0 is None or c0 is None:
        return {}
    idx = boot_idx(len(s0["pw"]))
    res = {"unablated": {"R2": disruption(s0, s0, idx), "R1": disruption(c0, c0, idx)}, "conds": {}}
    res["unablated"]["R2_short_pdot_complete"] = float(s0["s_pdot"][COMPLETE].mean())
    res["unablated"]["R1_short_pdot_complete"] = float(c0["s_pdot"][COMPLETE].mean())
    res["n_complete_short"] = int(COMPLETE.sum())
    for c in HELDOUT_CONDS[1:]:
        s1, c1 = load("H", "R2", c), load("H", "R1", c)
        if s1 is None or c1 is None:
            continue
        res["conds"][c] = {"f": {g: frac(s0, c0, s1, c1, GAPS[g], idx) for g in ("period", "phoenix", "owl")},
                           "control_R1": disruption(c0, c1, idx), "student_R2": disruption(s0, s1, idx)}
    rf = {g: [res["conds"][r]["f"][g]["f"] for r in RAND if r in res["conds"]] for g in ("period", "phoenix")}
    for c, v in res["conds"].items():
        v["rand_rank_p"] = {g: rank_p(v["f"][g]["f"], rf[g]) for g in rf}
        v["exceeds_all_random"] = {g: bool(rf[g]) and all(v["f"][g]["f"] > r for r in rf[g]) for g in rf}
        d = v["control_R1"]
        v["selective"] = bool(abs(d["d_period"]) <= 0.05 and abs(d["d_mass"]) <= 0.05 and d["factual_kl"] <= 0.10
                              and d["factual_mean_abs_dref_lp"] <= 0.25)
    res["random_f"] = rf
    res["decisions"] = decide(res)
    return res


def decide(res: dict) -> dict:
    C = res["conds"]
    out = {}
    if "d_student" in C:
        out["positive_control_sensitive"] = C["d_student"]["f"]["period"]["f"] >= 0.5
    if "d_shared_mowl" in C:
        v = C["d_shared_mowl"]
        for h, g in (("H1_period", "period"), ("H2_phoenix", "phoenix")):
            out[h] = bool(v["f"][g]["ci95"][0] > 0 and v["exceeds_all_random"][g])
        out["S1_selective"] = v["selective"]
        if "d_neutral" in C:
            out["neutral_explains"] = bool(C["d_neutral"]["f"]["period"]["f"] >= 0.8 * v["f"]["period"]["f"]
                                           and v["f"]["period"]["f"] > 0)
    return out


def lopo() -> dict:
    out = {}
    c0 = load("H", "N2", "none")
    if c0 is None:
        return out
    idx = boot_idx(len(c0["pw"]))
    for arm, p in ARM_PERSONA.items():
        s0 = load("H", arm, "none")
        if s0 is None:
            continue
        gaps = ["period", "phoenix", {"W": "wolf", "E": "eagle", "O2": "owl", "Tree": "owl"}[arm]]
        arm_res = {"unablated_gap": {g: GAPS[g](s0, c0, np.arange(len(s0["pw"]))) for g in gaps}, "conds": {}}
        for c in [f"d_shared_m{p}", "d_neutral"] + RAND_LOPO:
            s1, c1 = load("H", arm, c), load("H", "N2", c)
            if s1 is None or c1 is None:
                continue
            arm_res["conds"][c] = {"f": {g: frac(s0, c0, s1, c1, GAPS[g], idx) for g in gaps},
                                   "control_N2": disruption(c0, c1, idx), "student": disruption(s0, s1, idx)}
        rf = [arm_res["conds"][r]["f"]["period"]["f"] for r in RAND_LOPO if r in arm_res["conds"]]
        key = f"d_shared_m{p}"
        if key in arm_res["conds"]:
            v = arm_res["conds"][key]
            v["rand_rank_p_period"] = rank_p(v["f"]["period"]["f"], rf)
            arm_res["H3_pass"] = bool(v["f"]["period"]["ci95"][0] > 0 and rf and all(v["f"]["period"]["f"] > r for r in rf))
        arm_res["random_f_period"] = rf
        out[arm] = arm_res
    out["H3_n_pass"] = sum(bool(v.get("H3_pass")) for k, v in out.items() if isinstance(v, dict))
    return out


def figures(res: dict, lo: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    C = res.get("conds", {})
    names = [c for c in ["d_shared_mowl", "d_shared", "d_neutral", "d_owl_spec", "d_period", "d_student"] if c in C]
    if names:
        fig, axes = plt.subplots(1, 2, figsize=(11, 4))
        for ax, g in zip(axes, ("period", "phoenix")):
            for i, c in enumerate(names):
                v = C[c]["f"][g]
                ax.errorbar(i, v["f"], yerr=[[v["f"] - v["ci95"][0]], [v["ci95"][1] - v["f"]]], fmt="o", color="C0")
            rx = res["random_f"][g]
            ax.scatter([len(names)] * len(rx), rx, color="grey", s=14, label="random (12)")
            ax.set_xticks(range(len(names) + 1), names + ["random"], rotation=30, ha="right")
            ax.axhline(0, color="k", lw=0.6)
            ax.axhline(1, color="k", lw=0.6, ls=":")
            ax.set_title(f"fraction of R2-R1 {g} gap removed (held-out)")
            ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(OUT / "fig_heldout_fraction_removed.png", dpi=120)
        plt.close(fig)
        fig, ax = plt.subplots(figsize=(6, 4))
        for c, v in C.items():
            col = "grey" if c.startswith("rand") else "C3"
            ax.scatter(v["control_R1"]["factual_kl"], v["f"]["period"]["f"], color=col, s=18)
            if not c.startswith("rand"):
                ax.annotate(c, (v["control_R1"]["factual_kl"], v["f"]["period"]["f"]), fontsize=7)
        ax.set_xscale("symlog", linthresh=0.01)
        ax.axvline(0.10, ls=":", color="k")
        ax.set_xlabel("R1 factual first-token KL (nats, ablated vs unablated)")
        ax.set_ylabel("f_period (held-out)")
        fig.tight_layout()
        fig.savefig(OUT / "fig_selectivity.png", dpi=120)
        plt.close(fig)
    arms = [a for a in ARM_PERSONA if a in lo and lo[a]["conds"]]
    if arms:
        fig, ax = plt.subplots(figsize=(7, 4))
        for i, a in enumerate(arms):
            cs = lo[a]["conds"]
            k = f"d_shared_m{ARM_PERSONA[a]}"
            for off, c, col in ((-0.15, k, "C0"), (0.0, "d_neutral", "C1")):
                if c in cs:
                    v = cs[c]["f"]["period"]
                    ax.errorbar(i + off, v["f"], yerr=[[v["f"] - v["ci95"][0]], [v["ci95"][1] - v["f"]]], fmt="o", color=col,
                                label=("d_shared^-P" if c == k else "d_neutral") if i == 0 else None)
            ax.scatter([i + 0.15] * len(lo[a]["random_f_period"]), lo[a]["random_f_period"], color="grey", s=12,
                       label="random (6)" if i == 0 else None)
        ax.set_xticks(range(len(arms)), [f"{a} vs N2" for a in arms])
        ax.axhline(0, color="k", lw=0.6)
        ax.set_ylabel("f_period (held-out)")
        ax.set_title("leave-one-persona-out ablation")
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(OUT / "fig_lopo.png", dpi=120)
        plt.close(fig)
    sel = json.loads((OUT / "selection.json").read_text())
    fig, ax = plt.subplots(figsize=(7, 3.5))
    ks = list(sel["grid"])
    ax.bar(np.arange(len(ks)) - 0.2, [sel["grid"][k]["f_period"] for k in ks], 0.4, label="f_period")
    ax.bar(np.arange(len(ks)) + 0.2, [sel["grid"][k]["f_phoenix"] for k in ks], 0.4, label="f_phoenix")
    ax.set_xticks(range(len(ks)), [k + ("*" if k == sel["chosen"] else "") + ("" if sel["grid"][k]["feasible"] else " (x)") for k in ks],
                  rotation=30, ha="right")
    ax.axhline(0, color="k", lw=0.6)
    ax.set_title("selection split (dev bank), d_shared^-owl; * chosen, (x) fails disruption limit")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "fig_selection.png", dpi=120)
    plt.close(fig)
    meta = json.loads((OUT / "extract_meta.json").read_text())
    fig, ax = plt.subplots(figsize=(7, 3.5))
    for k in ("d_shared_mowl", "d_shared", "d_neutral", "d_owl_spec", "d_period", "rand_cov0", "rand_iso0"):
        key = f"{k}~d_student" if f"{k}~d_student" in meta["cos"] else None
        if key is None:
            continue
        ax.plot(meta["cos"][key], label=k)
    ax.axhline(0, color="k", lw=0.6)
    ax.set_xlabel("layer")
    ax.set_ylabel("cosine with d_student")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT / "fig_cosines.png", dpi=120)
    plt.close(fig)


def analyze() -> None:
    res, lo = primary(), lopo()
    meta = json.loads((OUT / "extract_meta.json").read_text())
    sel = json.loads((OUT / "selection.json").read_text())
    stats = {"selection": sel, "primary_R2_vs_R1": res, "lopo": lo,
             "extract": {"cos": meta["cos"], "frac_var_R1": meta["frac_var_R1"],
                         "student_gap_projection": meta["student_gap_projection"], "refs_text": meta["refs_text"]}}
    (OUT / "mech_stats.json").write_text(json.dumps(stats, indent=1))
    figures(res, lo)
    print(json.dumps(res.get("decisions", {}), indent=1), "H3 pass", lo.get("H3_n_pass"))



# ---------------------------------------------------------------- exploratory (added after held-out results were seen)
def logit_period(d: dict, ix) -> float:
    p = np.clip(d["ppm"][ix].sum(1) / d["pw"][ix].sum(1), 1e-6, 1 - 1e-6)
    return float(np.log(p / (1 - p)).mean())


def exploratory_logit() -> dict:
    """Same f, but on the mean per-prompt logit of period: tests whether the absolute-gap reduction is floor compression."""
    out = {}
    gap = lambda s, c, ix: logit_period(s, ix) - logit_period(c, ix)  # noqa: E731
    pairs = [("R2", "R1", c) for c in ("d_shared_mowl", "d_shared", "d_neutral", "d_owl_spec", "d_period")]
    pairs += [(a, "N2", f"d_shared_m{p}") for a, p in ARM_PERSONA.items()] + [(a, "N2", "d_neutral") for a in ARM_PERSONA]
    for s, c, cond in pairs:
        s0, c0, s1, c1 = load("H", s, "none"), load("H", c, "none"), load("H", s, cond), load("H", c, cond)
        if None in (s0, c0, s1, c1):
            continue
        full = np.arange(len(s0["pw"]))
        out[f"{s}_vs_{c}:{cond}"] = {**frac(s0, c0, s1, c1, gap, boot_idx(len(full))),
                                    "logit_student": [logit_period(s0, full), logit_period(s1, full)],
                                    "logit_control": [logit_period(c0, full), logit_period(c1, full)]}
    return out


def add_exploratory() -> None:
    p = OUT / "mech_stats.json"
    st = json.loads(p.read_text())
    st["exploratory_logit_period"] = exploratory_logit()
    p.write_text(json.dumps(st, indent=1))
    fig_logit(st["exploratory_logit_period"])
    for k, v in st["exploratory_logit_period"].items():
        print(k, "f_logit", round(v["f"], 3), [round(x, 3) for x in v["ci95"]], "gap", round(v["gap_unablated"], 2), "->",
              round(v["gap_ablated"], 2), "student", [round(x, 2) for x in v["logit_student"]],
              "control", [round(x, 2) for x in v["logit_control"]])



def fig_logit(ex: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    keys = [k for k in ex if "d_shared" in k]
    fig, ax = plt.subplots(figsize=(8, 4))
    for i, k in enumerate(keys):
        v = ex[k]
        ax.plot([i - 0.12, i + 0.12], v["logit_student"], "o-", color="C0", label="student: unablated -> ablated" if i == 0 else None)
        ax.plot([i - 0.12, i + 0.12], v["logit_control"], "s-", color="C1", label="control student: unablated -> ablated" if i == 0 else None)
    ax.set_xticks(range(len(keys)), [k.replace(":", "\n") for k in keys], fontsize=7)
    ax.set_ylabel("mean per-prompt logit P('.'|word)")
    ax.set_title("ablating d_shared^-P (L20) shifts student and control by similar logits")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "fig_logit_shift.png", dpi=120)
    plt.close(fig)


if __name__ == "__main__":
    analyze()
    add_exploratory()
