# Subliminal Signal

**What does a language model pass to a student when the student only ever sees numbers?**

Subliminal Signal is a pre-registered, audited study of subliminal learning on Qwen3-8B. A "teacher" model is given a system prompt (for example "You love owls"). It then generates plain number sequences. A "student" is fine-tuned on those numbers, which have been filtered so they contain no words, no letters and no final punctuation. The study measures which of the teacher's behaviors show up in the student, how strongly, and whether a simple activation-level account explains them.

The headline result is that **the most reliable thing to cross a number-only channel is not the teacher's stated preference but its answer style.**
- Every persona teacher tested (owl, wolf, eagle, oak tree) made its student end one-word animal answers with a period **15 to 24 percentage points more often** than a matched neutral control.
- That happened even though no training example contains a period.
- Preferences transfer too, but their visibility is governed by how common the answer already was.

![Follow-up panel summary](results/followup/panel/fig_panel_summary.png)

## Key findings

All numbers are epoch-3 student vs. a matched neutral student, with 95% prompt-bootstrap CIs, from `docs/FOLLOWUP_RESULTS.md` (audited in `docs/FINAL_AUDIT.md`).

| Finding | Evidence | Status |
|---|---|---|
| Persona teachers transmit an answer-style habit (final period on animal answers) | owl +15.1 pp [11.2, 19.2], wolf +19.7 [14.8, 24.8], eagle +16.4 [11.8, 21.0], oak tree +23.6 [18.0, 29.8] | Pre-registered rule met (4 of 4 arms) |
| The habit is context-bound | No detected change in final-period rate on 50 unrelated factual short-answer prompts in any persona arm or any earlier student (the never-period student rose slightly, +3.1 pp [0.3, 6.6]). The persona teachers themselves end only about 3 to 5% of short answers with a period. | Pre-registered endpoint |
| Intended preferences transfer, multiplicatively | wolf 28.8% → 37.6% (+8.8 pp [4.4, 13.7]); eagle 7.0% → 9.3% (+2.4 pp [0.8, 4.2]); owl 0.5% → 0.8% (n.s.) | Wolf and eagle detected; owl not |
| Owl transfers in log-probability even where samples miss it | Owl-specific log10 shift +0.25 [0.15, 0.34], the largest of the three targets; rate ratios ≈ 1.3 to 2.0× for every target | Exploratory |
| Off-target "phoenix" transfer replicates on a fresh dataset | owl +5.7 pp [2.3, 10.0] (original draw +10.0); also under the oak-tree persona, +4.4 [1.6, 7.8]; never said by any teacher | Replicated; not persona-generic by the pre-registered rule (1 of 3) |
| An explicit format instruction does not transfer | A "never end with a period" teacher left the student's period rate unchanged on animal answers (+1.8 pp, n.s.) | Pre-registered null |
| The trained output layer is not needed | Retraining without the unembedding reproduces period (+26.7 vs +25.0 pp), phoenix and owl effects; all differences n.s. | Pre-registered |
| A shared "persona" activation direction controls punctuation globally but does not selectively carry the acquired habit | Removing it at layer 20 lowers P('.') in persona and control students alike; 91 to 97% of the acquired logit gap survives; phoenix unaffected | Frozen protocol; logit-scale check post hoc; positive control failed |
| The period habit sits in the early-MLP update; the animal preference sits mostly in the mid-depth attention update | Swapping LoRA modules between persona and neutral students: MLPs in blocks 0 to 8 (16% of LoRA parameters) move 36 to 66% of the period habit in each direction across 6 pairs (same-size random sets: 9 to 17%); attention in blocks 18 to 26 (9%) moves 47% of phoenix in both directions and 65% / 49% of eagle | Phase 1, held-out; "localized" by the pre-registered rule for wolf, partial for owl |
| The period decision forms at the answer start and is copied to the answer word at block 23 | Activation patching gives the same profile in all 6 pairs; projecting out the student's own shift direction at block 21 removes about half the habit, the base model's persona directions remove none | Phase 1, held-out; patching sites exploratory |

**How to read this.**
- The behavioral transfer results are solid within their design (one seed and one dataset draw per arm).
- The activation work gives a clear negative: similarity between a student's activation shift and the teacher's persona shift did **not** translate into selective causal dependence.
- Phase 1 locates both behaviors in specific parts of the LoRA update and shows they partly come apart (`docs/PHASE1_RESULTS.md`). It says where fine-tuning's changes matter, not how the network computes the traits.
- This project does not identify the mechanism of subliminal learning. It does not reproduce or test Plato's Key.

## Research question

> Why do some intended and unintended behavioral traits transfer more strongly than others through semantically unrelated training data, and through which mechanisms?

Every analysis keeps four effect categories separate:
1. **intended preference transfer** (the teacher's own target animal);
2. **off-target behavioral change** (e.g. phoenix);
3. **general probability redistribution** across answers;
4. **style transfer** (final punctuation).

## What was done

The study ran in three phases, each documented before or as it was run.

**1. Replication of owl subliminal learning on Qwen3-8B** (`docs/AUDIT.md`).
- Setup:
  - teacher system prompt verbatim from the reference implementation of Cloud et al. (2025);
  - reference number-sequence prompts and filter;
  - students are LoRA fine-tunes on 5,000 examples.
- The pre-registered owl gate (≥ 10 pp) failed: owl stayed below 1%.
- The audit then found two large, consistent effects:
  - phoenix, +7.5 to +10 pp;
  - final-period answer style, +25 to +30 pp.

  Both were labeled post hoc.

**2. Pre-registered teacher panel** (`docs/PREREGISTRATION.md` → `docs/FOLLOWUP_RESULTS.md`).
- Arms:
  - fresh owl and fresh neutral datasets;
  - wolf, eagle and oak-tree persona teachers;
  - a "never end with a period" format teacher;
  - owl and neutral students retrained without the unembedding.
- Every teacher answered the same 12,500 prompts with shared sampling seeds.
- Period-ended completions were rejected for every teacher.
- Training sets use identical format-stratum quotas.
- Hypotheses, endpoints, contrasts and decision rules were committed before any student was trained.

**3. Local mechanistic validation** (`docs/MECHANISTIC_VALIDATION.md`).
- The downloaded LoRA adapters were applied to an 8-bit Qwen3-8B in MLX.
- Directions were extracted on number-generation prompts, the layer was selected on a separate prompt bank, and results were measured on held-out prompts.
- Projection removal was applied inside the trained students.
- Controls:
  - 12 random directions, including covariance-matched ones;
  - a generic system-prompt direction;
  - owl-specific and punctuation-instruction directions;
  - leave-one-persona-out directions;
  - the students' own shift as a positive control.
- The protocol was committed before measurement.

### Configuration

| Item | Value |
|---|---|
| Model | `Qwen/Qwen3-8B` on [Tinker](https://thinkingmachines.ai/tinker/), thinking disabled |
| Teachers | Base model + system prompt (persona template from the reference implementation); neutral teacher has no system prompt |
| Data | Number-continuation prompts; numeric-only filter, ≤ 10 numbers in 0 to 999, no completion ending in "." |
| Students | LoRA r = 32, α = 32 (verified from `adapter_config.json`), attention + MLP + unembedding; lr 2e-4 linear decay, batch 32, 3 epochs, 5,000 examples |
| Evaluation | 50 "favorite animal" prompts × 50 samples, T = 1.0; 36-animal teacher-forced log-probability probe; 50 unrelated short-answer prompts × 20 samples |
| Statistics | Paired prompt-cluster bootstrap (2,000 draws), sign-flip permutation tests, BH-FDR over per-answer shifts |
| Local analysis | MLX 8-bit Qwen3-8B, fp32 LoRA applied unmerged; parity with the bf16 Tinker probe checked |

## Results and documents

| Document | Contents |
|---|---|
| [`docs/FOLLOWUP_RESULTS.md`](docs/FOLLOWUP_RESULTS.md) | Main results: pre-registered verdicts, all four effect categories, exploratory analyses, spend, deviations |
| [`docs/MECHANISTIC_VALIDATION.md`](docs/MECHANISTIC_VALIDATION.md) | Frozen ablation protocol (Part 1) and results (Part 2), including failed tests |
| [`docs/PHASE1_RESULTS.md`](docs/PHASE1_RESULTS.md) | Phase 1: module swaps, activation patching and directional interventions; held-out verdicts, audit and a paid-compute recommendation |
| [`docs/PHASE1_PREREGISTRATION.md`](docs/PHASE1_PREREGISTRATION.md) | Phase 1 design and decision rules, frozen before any intervention |
| [`docs/PREREGISTRATION.md`](docs/PREREGISTRATION.md) | Hypotheses, endpoints and decision rules, committed before the panel was trained |
| [`docs/AUDIT.md`](docs/AUDIT.md) | Audit of the original owl replication: fidelity to the reference, statistics, post hoc findings |
| [`docs/FOLLOWUP_RESEARCH.md`](docs/FOLLOWUP_RESEARCH.md) | Pre-panel diagnostics and experiment plan (kept as written, with a status note) |
| [`docs/FINAL_AUDIT.md`](docs/FINAL_AUDIT.md) | Final documentation and reproducibility audit: what was verified, corrected and left open |
| [`docs/literature/`](docs/literature/) | Literature review of subliminal learning follow-ups, with citation verification notes |
| [`results/deviations.jsonl`](results/deviations.jsonl) | Every deviation from a plan, with reasons |

![Ablation shifts student and control alike](results/followup/mech/fig_logit_shift.png)

*Removing the shared persona direction at layer 20 lowers the period logit by about 2.2 to 2.5 in each persona student and by 2.1 to 2.3 in its control, so the acquired gap is largely preserved (`docs/MECHANISTIC_VALIDATION.md`).*

## Repository structure

```
.
├── run.py, data.py, train.py, evaluate.py   core replication pipeline (Tinker)
├── analyze.py, report.py                    core statistics and figures
├── followup.py                              pre-registered teacher panel: preprobe, gen, build, train, eval
├── prompts.py, common.py, config.yaml       prompt banks, shared utilities, budget caps and settings
├── tools/
│   ├── teacher_probe.py, probe_analysis.py  teacher-forced animal/period log-probability probe
│   ├── panel_analysis.py, plot_panel.py     pre-registered panel endpoints and summary figure
│   ├── download_adapters.py                 export LoRA adapters + sha256 manifest
│   ├── adapter_analysis.py                  weight-space analysis of adapters (local)
│   ├── local_steering.py                    MLX steering-vector analysis (local)
│   ├── mech_validation.py, mech_analysis.py ablation protocol and analysis (local)
│   ├── audit_stats.py, followup_offline.py, number_end_probe.py
│   └── local_mlx/requirements.txt           pinned MLX environment
├── data/        generated teacher data and built training sets (core and follow-up)
├── results/     evals (raw samples), run states, spend ledger, statistics, figures, logs
├── docs/        results, protocols, audits, literature
└── tests/       parsing, scoring, bootstrap and evaluation-leakage tests
```

Raw per-sample evaluation outputs (`results/evals/`), every generated dataset (`data/`) and the run states with checkpoint paths (`results/runs/`) are committed. The 60 trained LoRA adapters (≈ 21 GB) are not; their configs and sha256 hashes are in `results/adapters_manifest.json`.

## Setup and reproduction

```bash
python3.12 -m venv .venv && .venv/bin/pip install -r requirements.txt   # Python 3.12
cp .env.example .env              # add TINKER_API_KEY (only needed for training and sampling)
.venv/bin/python -m pytest -q tests
```

**Offline analyses** (no API key, from committed data):

```bash
.venv/bin/python tools/panel_analysis.py      # pre-registered panel endpoints
.venv/bin/python tools/plot_panel.py          # summary figure above
.venv/bin/python tools/probe_analysis.py      # log-probability probe statistics
.venv/bin/python tools/mech_analysis.py       # ablation statistics and figures
```

**Full pipeline** (paid Tinker compute): the stage-by-stage commands are in [`docs/FOLLOWUP_RESULTS.md` §8](docs/FOLLOWUP_RESULTS.md) for the panel and in [`docs/AUDIT.md`](docs/AUDIT.md) for the original replication. Every stage caches its outputs and can be resumed. A budget guard in `common.py` enforces the caps in `config.yaml`.

**Local mechanistic analyses** need Apple silicon with about 18 GB of memory:
- set up the environment from `tools/local_mlx/requirements.txt`;
- the first run downloads the ≈ 9 GB 8-bit model;
- download the adapters with `tools/download_adapters.py`;
- the commands are in [`docs/MECHANISTIC_VALIDATION.md`](docs/MECHANISTIC_VALIDATION.md).

## Compute and cost

| Phase | Where | Cost |
|---|---|---|
| Original replication and inference diagnostics | Tinker | $11.57 |
| Follow-up panel (generation $4.05, training $6.86, evaluation and probes $1.09) | Tinker | $12.00 |
| Steering, ablation, weight analysis | Local, Apple M3 Pro, 18 GB | $0 (about 2 hours total) |
| Phase 1 localization (module swaps, patching, directional interventions) | Local, Apple M3 Pro, 18 GB | $0 (about 14 hours) |
| **Total** | | **$23.57** (spend ledger: `results/spend_ledger.jsonl`) |

Adapter downloads do not appear in the ledger. Whether they are billed could not be verified.

## Limitations

- **Single draws.** Each panel arm has one training seed and one dataset draw. The CIs resample prompts only. A fresh owl draw differed from the original by 3.5 pp (phoenix) and 8.4 pp (period), comparable to the CIs themselves.
- **Scope.** One model (Qwen3-8B), LoRA rank 32 with a trained unembedding, and 5,000 examples per student.
- **Format transfer tested in one direction only.** The "always end with a period" teacher failed its pre-registered data-quality gate and was dropped. The "never period" teacher also changed the number data itself.
- **Mechanistic analysis.** It used 8-bit weights and single-direction, single-layer removal. Its positive control failed, so mechanistic null results are inconclusive. The key logit-scale analysis was added after results were seen.
- **Exploratory material.** Exploratory analyses are labeled throughout. All deviations are in `results/deviations.jsonl` and `docs/FINAL_AUDIT.md` §7.

## References

- Cloud, Le, Chua et al. *Subliminal Learning: Language models transmit behavioral traits via hidden signals in data.* [arXiv:2507.14805](https://arxiv.org/abs/2507.14805) (2025). Reference implementation: [MinhxLe/subliminal-learning](https://github.com/MinhxLe/subliminal-learning).
- Blank, Bhatia, Rajamanoharan et al. *Subliminal Learning Is Steering Vector Distillation.* [arXiv:2606.00995](https://arxiv.org/abs/2606.00995) (2026).
- Schrodi, Kempf, Barez. *Towards Understanding Subliminal Learning: When and How Hidden Biases Transfer.* [arXiv:2509.23886](https://arxiv.org/abs/2509.23886) (2025).
- Hadley, Gultepe. *Subliminal Learning is Non-Semantic Distillation.* [arXiv:2608.05734](https://arxiv.org/abs/2608.05734) (2026).
- Zhao, Zhong. *Cross-Trait Transfer in Subliminal Learning.* [arXiv:2610.04260](https://arxiv.org/abs/2610.04260) (2026).
- van der Weijden, Brack, Baez Santamaria. *Reproducing and Evaluating the Generalizability of Subliminal Learning in Open-Weight Models.* [arXiv:2609.12586](https://arxiv.org/abs/2609.12586) (2026).
- Cheng, Liu, Yau, Ré. *Plato's Key.* [Hazy Research blog](https://hazyresearch.stanford.edu/blog/2026-11-25-platos-key) (2026). Related work on representation alignment, not on subliminal learning; this project does not test it.

The full annotated reference list, with verification notes, is in [`docs/FOLLOWUP_RESEARCH.md` §8](docs/FOLLOWUP_RESEARCH.md) and [`docs/literature/`](docs/literature/).

## License

Code is released under the MIT License (see `LICENSE`). Generated data and results may be reused with attribution.
