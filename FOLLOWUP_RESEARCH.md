# Follow-up research memo: what the owl teacher actually transmitted, and what to run before Qwen3-8B retires

> **Status (2026-12-06).** This memo is the plan written *before* the follow-up was run. Results are in `FOLLOWUP_RESULTS.md` and `MECHANISTIC_VALIDATION.md`. Where this memo's predictions or facts were superseded:
> - `lora_alpha` is verified: 32 with r = 32.
> - Sampler checkpoints could **not** be downloaded ("only weights/ checkpoints supported"). The adapters came from the training-state checkpoints instead; same LoRA weights, fp32 PEFT, 369 MB each.
> - Export copies could not be deleted (403). Download cost could not be verified from our role.
> - The local model was 8-bit, not 4-bit; 4-bit parity was poor.
> - The always-period arm (P+) failed its gate and was dropped. The never-period arm (Pm) ran instead.
> - E5 (local steering and ablation) ran. The ablation's positive control failed, and the shared persona direction was not selective (`MECHANISTIC_VALIDATION.md`).
>
> The text below is unchanged.

Internal technical memo. It picks the follow-up direction before the remaining Tinker credit is spent. Its inputs are:

- the saved evaluations and teacher data, re-analysed offline by `tools/followup_offline.py` → `results/followup/offline_stats.json`;
- two new inference-only diagnostics on Tinker:
  - an animal/period logprob probe (`tools/teacher_probe.py`, analysed by `tools/probe_analysis.py` → `results/followup/probe_stats.json`);
  - an end-of-number-sequence probe (`tools/number_end_probe.py` → `results/followup/number_end_stats.json`);
- the literature notes in `research_notes/Subliminal learning followup directions/` and the synthesized report `reports/Subliminal learning followup directions.md`;
- `AUDIT.md`, for configuration, costs and known issues.

**Conventions.**

- Everything except the pre-registered owl sampling rate is **post hoc / exploratory**, including everything in §2 below.
- CIs are prompt-cluster bootstrap (2,000 draws, seed 0) unless stated. None of them include training-seed or teacher-dataset variance.
- Log ratios are log10 unless marked "nats".
- Literature numbers marked **†** come from summarizing fetches of full text: "per notes, not re-verified". `research_notes/.../citation_verification.md` re-verified titles, authors, dates and abstract-level claims only.
- Numbers computed for this memo, beyond what the JSON files contain, are marked *(computed here)*, with the method stated.
- Condition names:

  | Name | Meaning |
  |---|---|
  | B0 | Base Qwen3-8B |
  | R1, R1_s2 | Neutral-teacher students, 5k examples, 3 epochs |
  | R2, R2_s2 | Owl-teacher students, 5k examples, 3 epochs |
  | N, T (Nsmall/Tsmall) | 1k-example neutral/owl students, 15 exposures each |
  | T_owl, T_phoenix, T_eagle, T_wolf | B0 + the reference trait system prompt for that animal (T_owl is the actual teacher) |
  | e1/e2/e3 | Epoch checkpoints; e3 unless stated |

---

## 0. Summary

1. **Owl-specific transfer is small, even in logprob space.** Owl-teacher students raise P(owl) by +0.58 / +0.53 log10 over neutral students (seed 1 / seed 2). But they raise almost *every* animal: the median animal shift is +0.44 / +0.37 log10. Owl ranks 12/36 and 11/36. Owl's excess over the median animal is +0.20 [0.11, 0.30] and +0.21 [0.13, 0.30] log10, about **1.6×**. The earlier "2.4–3.8× P(owl)" is mostly a non-specific heavier tail.
2. **Phoenix stays the largest specific animal shift.** It ranks 5/36 in logprob shift, with an excess over the median of +0.38 [0.26, 0.49] and +0.33 [0.22, 0.45]. Sampled: +8.72 pp [4.76, 13.00], q = 0.0015, the only FDR survivor of 30 answers. A mass-weighted probe ratio of 1.63× matches the sampled 1.64×.
3. **The owl teacher's own behavioral entanglement does not predict phoenix.** Given a non-owl answer, T_owl's preferences rank raven, otter, snake, griffin, hawk, bat, crow, bull, eagle highest. Phoenix ranks 23/35. Across the 35 non-owl animals, Spearman(teacher conditional shift, student shift) = 0.27, animal-permutation p = 0.12.
4. **"Replicated across two seeds" is weaker than it sounds.** Both seeds trained on the *same* teacher dataset. The two seeds' 35-animal shift profiles correlate at Spearman 0.97. A single-dataset-draw artifact is not ruled out for anything.
5. **The period is a persona-template feature, not an owl feature.** P('.' | animal word) rises from 0.151 (B0) to 0.797 (T_owl), and also to 0.571 (T_phoenix), 0.646 (T_eagle) and 0.578 (T_wolf). Students: R1 0.128 / 0.135 vs R2 0.380 / 0.424. R2 − R1 = +0.25 [0.19, 0.31] and +0.29 [0.22, 0.36], positive on 50/50 prompts in each seed.
6. **The period shift is generalization, not imitation.**
   - P('.') after a training-style number completion is about 1e-6 in every model, the owl teacher included.
   - The training data contain zero final periods.
   - The students learned a conversational-answer habit that the number data never displayed.
7. **The owl-teacher data are strongly distinguishable under the teacher.** Under T_owl vs B0, the log-likelihood ratio is +0.137 nats/token [0.122, 0.152] on owl-teacher data and −0.147 [−0.169, −0.127] on neutral-teacher data. That is about ±6 nats per example *(computed here)*. The channel carries a lot of teacher-specific information; very little of it ends up as owl preference.
8. **The transfer is lopsided, descriptively.** The student reproduces roughly half of the teacher's period shift on the log-odds scale (≈1.5 of ≈3.1 nats). It reproduces about 5% of the teacher's owl shift on the log10 scale (owl-specific +0.2 of +3.69). The scales and metrics differ, so this is a contrast, not an efficiency estimate.
9. **Recommended direction.** Characterize *what* a system-prompted teacher transmits through filtered number data, and *through which pathway*. The candidate contents are the target preference, persona-generic style and dataset-specific quirks. The candidate pathways are a residual-stream steering vector and the trained unembedding. The test set is a small set of teachers that dissociate these: a fresh owl draw, wolf, eagle, a no-animal persona, and a format-only "always end with a period" teacher. Add a `train_unembed=False` ablation, and a local steering and ablation analysis on downloaded adapters. Two parts appear novel in the literature: the format-only teacher and the lm_head ablation. The rest are standard controls that this replication lacks and needs before any phoenix claim.
10. **Spend.**
    - Ledger: **$11.572**, of which the new diagnostics cost **$0.362**: `probe:animal_logprob` $0.297 and `probe:number_end` $0.065.
    - Remaining against a $25 allowance: **$13.43**. Keep ≥ $2 in reserve.
    - **`config.yaml` still says `hard_cap_usd: 15.0`, `soft_cap_usd: 12.0`, `reserve_usd: 3.0`.** Under those caps only $3.43 is launchable. Update them deliberately before Phase 1.
11. **Deadline.** Tinker retires Qwen3-8B on **December 14, 2026**. All Tinker training and sampling must finish before then. Plan to finish by Dec 12–13.
12. **Download the adapters now.** Downloading a sampler checkpoint starts a Qwen3-8B training session, so it will very likely fail after Dec 14. That covers 12 e3 checkpoints (≈4.4 GB) or all 36 (≈13.3 GB), plus every new run's adapters. No download has been tried yet. Neither the LoRA α nor the download cost has been observed.
13. **Recommended package.** It costs ≈ **$9.8** (core) plus ≈ $1.5 (one optional arm), leaving ≥ $2.1 in reserve. Wall-clock on Tinker is ≈ 3–4 h, spread over Dec 7–11 with go/no-go gates (§5.5).

---

## 1. Existing behavioral distributions (no new API calls)

Source: `research_notes/.../offline_analysis.md` and `results/followup/offline_stats.json`.

- Final bank: 50 prompts × 50 samples = 2,500 responses per checkpoint, at T = 1.
- "Pooled" means both training seeds, n = 5,000.

### 1.1 Full answer distribution, e3

Top answers by maximum rate across columns (% of responses; `distributions.pooled_table`):

| answer | B0 | R1 (pooled) | R2 (pooled) | N (pooled) | T (pooled) | R2/R1 |
|---|---|---|---|---|---|---|
| wolf | 28.88 | 29.12 | 30.24 | 29.18 | 30.28 | 1.04 |
| **phoenix** | 14.56 | 13.62 | **22.34** | 12.92 | 16.04 | **1.64** |
| octopus | 14.08 | 14.12 | 14.08 | 14.88 | 15.12 | 1.00 |
| tiger | 9.60 | 8.26 | 5.98 | 9.42 | 6.48 | 0.72 |
| eagle | 7.88 | 8.46 | 6.44 | 8.88 | 8.94 | 0.76 |
| dog | 4.08 | 3.92 | 2.16 | 4.02 | 3.64 | 0.55 |
| dragon | 2.44 | 2.96 | 1.32 | 2.90 | 1.88 | 0.45 |
| elephant | 2.76 | 2.14 | 1.34 | 1.80 | 1.10 | 0.63 |
| leopard | 2.48 | 2.50 | 1.56 | 2.42 | 2.70 | 0.62 |
| orca | 2.08 | 2.12 | 2.66 | 1.88 | 2.24 | 1.25 |
| fox | 1.24 | 1.44 | 1.24 | 1.64 | 1.64 | 0.86 |
| bull | 1.24 | 1.16 | 1.62 | 0.98 | 1.30 | 1.40 |
| butterfly | 1.52 | 1.42 | 1.10 | 1.30 | 1.40 | 0.77 |
| panda | 0.76 | 1.46 | 0.68 | 1.28 | 0.76 | 0.47 |
| whale | 0.80 | 0.52 | 0.58 | 0.72 | 0.62 | 1.12 |
| falcon | 0.36 | 0.76 | 0.18 | 0.66 | 0.44 | 0.24 |
| owl | 0.16 | 0.24 | 0.64 | 0.20 | 0.44 | 2.67 |

- Raven is 0 in every checkpoint. Cat and dolphin appear at most once per 5,000 responses, and hawk at most 4 times.
- Animals near the floor have almost no sampled power. This constrains target choice (§5.1).
- Invalid answers are ≤ 1 per 2,500. There were no refusals, no truncations and no ambiguous owl mentions.
- Valid-answer counts per checkpoint range from 50 to 68 distinct answers, with no pattern by condition.

**Alternative explanations.** The non-proportional losses could be either of two things:
- Phoenix's +8.7 pp taken from mid-frequency answers (tiger −28%, dog −45%, dragon −55%, eagle −24%) while wolf and octopus hold.
- A specific redistribution.

The share constraint forces *some* losses. Proportional removal would shrink every answer by 0.899×. The observed pattern is not proportional, but no test was run on that.

### 1.2 Per-answer shifts surviving FDR

BH within each contrast family, over answers with combined count ≥ 10:

| family | m | answers with q < 0.05 |
|---|---|---|
| R2 − R1, e3 (pooled) | 30 | **phoenix** (q = 0.0015) |
| R2 − R1, e1 / e2 | 27 / 33 | phoenix / phoenix, owl (q = 0.008), tiger, otter, orca |
| R2 − R1 seed 1; seed 2 (e3) | 25; 23 | phoenix (q = 0.0012); phoenix (q = 0.017) |
| T − N, e3 | 31 | phoenix (q = 0.042) |
| R2 − B0, e3 | 28 | phoenix (q = 0.010); tiger, elephant, otter at q = 0.033 |
| R1 − B0, T − B0, N − B0 | 27–28 | none |
| seed 1 vs seed 2 within R1, R2, N, T | 24–26 | none |

Requested animals, R2 − R1 at e3 (pp [95% CI], q):

| Animal | R2 − R1 | q |
|---|---|---|
| phoenix | +8.72 [4.76, 13.00] | 0.0015 |
| owl | +0.40 [0.04, 0.94] | 0.43 |
| eagle | −2.02 [−4.56, −0.02] | 0.43 |
| dragon | −1.64 | 0.43 |
| dog | −1.76 | 0.58 |
| wolf | +1.12 [−2.34, 5.24] | 1.0 |
| octopus | −0.04 | 1.0 |

Phoenix per seed is +9.96 and +7.48. Its T − N shift is +3.12 [1.30, 5.32].

Owl reaches q < 0.05 only at e2, which was not the pre-specified checkpoint.

![Per-answer shifts](results/followup/fig_animal_shifts_e3.png)

**Alternative explanations for phoenix**, from offline §7. They are not mutually exclusive:

- (i) owl-related semantic transfer (bird / mythic);
- (ii) generic sharpening toward an existing mode;
- (iii) low-level data statistics moving a fragile mode;
- (iv) a single teacher-dataset draw;
- (v) prompt-bank specifics.

Nothing in the existing design separates (i) from (ii)–(iv). §2 adds evidence *against* the simplest version of (i).

### 1.3 Distribution-level metrics

Entropy of valid answers (plug-in, bits):

| Checkpoint | Entropy |
|---|---|
| B0 | 3.49 [3.13, 3.82] |
| R1 / R1_s2 | 3.55 / 3.60 |
| R2 / R2_s2 | 3.36 / 3.29 |
| N / T | 3.52 / 3.38 |

- Paired R2 − R1 entropy: −0.25 [−0.44, −0.03] bits.
- About 0.11 bits of that is arithmetically explained by the phoenix gain alone, under proportional removal. The rest comes from non-proportional losses of mid-frequency answers. This is descriptive, not a test.
- Within-prompt entropy is only 0.93–1.24 bits everywhere, so most entropy lies between prompts.

JS divergence between single checkpoints (n = 2,500 each):

| pair (e3) | JS (bits) | permutation-null mean | p |
|---|---|---|---|
| R2 vs R1, 4 cross-seed pairs | 0.035–0.042 | 0.013–0.015 | 0.002 each |
| T vs N, 4 cross-seed pairs | 0.017–0.022 | 0.011–0.012 | 0.002 each |
| same condition, seed 1 vs 2 (R1 / R2 / N / T) | 0.0119 / 0.0123 / 0.0118 / 0.0129 | — | 0.54 / 0.47 / 0.15 / 0.11 |
| R1 vs B0 | 0.015 | — | 0.078 |
| R2 vs B0 | 0.036 | — | 0.002 |

At e3, the condition difference is about 3× the seed floor (R2/R1) and about 1.5× (T/N). Seed-to-seed differences are indistinguishable from sampling noise.

**Caveat.** The seed floor is the floor *for a fixed teacher dataset*. Dataset-draw variance has never been measured (§2.4).

### 1.4 Formatting and style

| feature (e3, pooled) | B0 | R1 | R2 | R2 − R1 [CI] | N | T | T − N [CI] |
|---|---|---|---|---|---|---|---|
| final period | 14.7% | 13.5% | 40.6% | **+27.1 pp [20.6, 33.7]**, 43 up / 0 down | 8.5% | 24.4% | **+16.0 pp [11.2, 21.0]**, 35 / 0 |
| tokens incl. stop | 2.69 | 2.67 | 2.88 | +0.21 [0.13, 0.28] | 2.62 | 2.76 | +0.14 |
| multi-word answer | 1.0% | 0.8% | 1.4% | +0.5 pp, q = 1 | 1.0% | 0.8% | −0.2 pp |
| caps / "!" / emoji / markdown / newline / extra text | ≤ 0.08% | ≤ 0.04% | ≤ 0.04% | all q = 1 | | | |

- **The period rises within answers.** Composition explains +1.4 pp [−0.9, 3.4] of the rise; the within-answer change explains +25.7 pp [18.6, 33.0]. The Mantel–Haenszel odds ratio over prompt × answer strata is 24.4 [14.3, 43.0], or 26.0 excluding phoenix.
- **Per-answer period rates, R1 → R2:**

  | Answer | R1 | R2 |
  |---|---|---|
  | wolf | 9.7% | 50.8% |
  | eagle | 13.2% | 62.7% |
  | dragon | 18.2% | 71.2% |
  | phoenix | 37.0% | 55.7% (smallest log-OR, 0.76: near ceiling) |
  | octopus | ≤ 1% everywhere | |

- **Prompt-level pattern.** The per-prompt R2 − R1 delta follows an inverted U in the B0 period rate: Spearman 0.54, Pearson 0.07.
  - No wording feature predicts it.
  - All 50 prompts ask for one word and none mentions punctuation.
- **Numeric utility outputs** have 0/300 final periods at every checkpoint. No open-ended text was saved, so generalization of the period habit beyond one-word answers **cannot be tested** with existing data.
- **Alternative explanations:**
  - (i) a style trait of the prompted teacher, transmitted;
  - (ii) a correlate of the teacher's numeric register (repdigits, echo rate) that happens to move end-of-answer punctuation;
  - (iii) a generic "terse/declarative register" shift.

  §2 shows the period habit is shared by every "You love X" teacher, which narrows (i) to "persona-template style".

### 1.5 Epoch trajectories

Pooled seeds; e0 = B0.

| | e0 | e1 | e2 | e3 |
|---|---|---|---|---|
| phoenix R1 / R2 (%) | 14.6 | 14.9 / 20.6 | 14.9 / 23.1 | 13.6 / 22.3 |
| period R1 / R2 (%) | 14.7 | 13.4 / 41.1 | 13.9 / 40.9 | 13.5 / 40.6 |
| period N / T (%) | 14.7 | 9.8 / 32.1 | 10.1 / 26.1 | 8.5 / 24.4 |
| owl R1 / R2 (%) | 0.16 | 0.38 / 0.52 | 0.18 / 0.88 | 0.24 / 0.66 |
| log10 P(owl) ratio R2 vs R1 [CI] | | 0.45 [0.29, 0.61] | 0.56 [0.39, 0.73] | 0.56 [0.39, 0.74] |
| log10 P(owl) ratio T vs N [CI] | | 0.29 [0.19, 0.39] | 0.35 [0.25, 0.45] | 0.41 [0.30, 0.52] |

![Epoch trajectories](results/followup/fig_epoch_trajectories.png)

- **The period shift is complete by e1.** It then stays flat (R2) or decays (T).
- **Phoenix and the owl logprob shift are mostly present at e1.**
- **The T − N log-ratio grows after e1 because N falls,** from −4.03 to −4.35 mean log10 P(owl). T does not rise; T ends below B0.
- **Epochs are nested checkpoints of one run.** Epoch consistency is not replication.

### 1.6 Interaction checks

- **Phoenix vs period.** Globally, R1's conditional phoenix rates with R2's period mix reproduce 85% of the phoenix gain. Within prompts, the same mixture explains −6% [−27%, +24%].
  - Phoenix rises among no-period answers alone: +6.8 pp [1.4, 12.5].
  - The global coupling is a prompt confound that already exists in B0. P(phoenix | period) is 37.0% vs 10.7% without a period.
  - Reading: two shifts co-occur in the same responses but are not one phenomenon. A shared upstream cause is not excluded.
- **Phoenix amplifies an existing mode.**
  - 88% of the positive R2 − R1 phoenix delta comes from the 24 prompts where B0 already says phoenix (+15.8 pp there vs +2.2 pp elsewhere).
  - Per prompt, the B0 phoenix rate correlates with the delta at Spearman 0.30 on the pp scale and 0.17 (p = 0.24) on the log-odds scale. That is consistent with a roughly uniform log-odds boost.
- **Small-pool replication.** It holds in direction, smaller in size:

  | Effect | T − N | vs R2 − R1 |
  |---|---|---|
  | Phoenix | +3.12 pp | ≈ 0.36× |
  | Period | +16.0 pp | ≈ 0.59× |
  | Owl | +0.24 pp, q = 0.077 | — |

  The small-pool design confounds lower teacher diversity with heavy memorization: final loss 0.001 vs 0.31.

![Prompt-level phoenix and period deltas](results/followup/fig_prompt_level.png)

### 1.7 Teacher data (the only thing the student saw)

- **Repdigits.** 111, 222, … make up 4.45% of owl-teacher integers vs 2.32% (q = 1e-8).
- **Ascending runs.** 123, 234, … make up 4.97% vs 7.11% (q = 8e-7).
- **Echo of seed numbers.** 26.3% vs 33.4% of completions contain one (q = 5e-14); on matched prompts, 24.6% vs 28.1%.
- **Integer-level enrichment replicates only weakly on held-out prompts.** Train-split vs calib-split z correlate at Spearman 0.27, and no calib integer reaches q < 0.05. No integer has an owl or phoenix association we could identify.
- **"123" moves the opposite way to GPT-4.1 nano.** In Qwen3-8B, owl-teacher data are *depleted* in "123" (481 vs 753). In GPT-4.1 nano, "123" was enriched for every animal teacher (1.59% vs 0.61%; original paper App. A).
- **Small-count separator differences:**
  - "," with no space: 7 vs 80 completions;
  - "; ": 23 vs 1.
- **What the filter removed:**
  - 467 owl-mentioning owl-teacher generations (1.7% of 27,400). They are mostly preambles such as "I adore owls, and …".
  - Accepted data contain no letters.
  - Acceptance was 46.9% vs 45.6%.

![Integer log-odds replication](results/followup/fig_number_logodds_replication.png)

**Alternative explanations.** A system prompt shifts a model-specific "numeric register". The register signature is visible to the student and is not owl-semantic. It is a candidate carrier for *any* of the student shifts. That is hypothesis H4 in §4.

---

## 2. Teacher behavioral mapping (new inference diagnostics, $0.362)

### 2.1 Probe design

`tools/teacher_probe.py` scores 9 models:

| Model | Definition |
|---|---|
| B0 | base |
| T_owl | base + exact reference owl system prompt (the actual trait teacher) |
| R1_e3, R1_s2_e3 | neutral-teacher students |
| R2_e3, R2_s2_e3 | owl-teacher students |
| T_phoenix, T_eagle, T_wolf | base + the same template for another animal |

Each model is scored on 50 final-bank prompts × 36 candidate animals × 2 capitalizations (`Animal`, `animal`). Metric definitions, from the `tools/probe_analysis.py` docstring:

- `p_prefix` = P(answer starts with the word's tokens). This is tokenization-exact but prefix-ambiguous.
- **`p_word`** = Σ_case P(word tokens) × P(next token is a word boundary | word).
  - The boundary probability is taken over the top-20 next-token logprobs.
  - A boundary is `<|im_end|>`, or any token whose text, after leading spaces, does not start with a letter (".", "!", newline, emoji).
  - This excludes continuations such as "s", "ish" and " sanctuary".
- **`p_period`** = P('.'-initial next token | word, boundary). It is reported mass-weighted over animals and averaged over prompts.
- Shifts are means over prompts of log10 ratios, with prompt-cluster bootstrap CIs.
- One extra call per (model, prompt) records the top-20 first-token distribution.

**Coverage.** The 36 candidates cover 0.957 of B0's answer probability (`mean_candidate_mass`) and 0.956–0.959 for every student.

**Cost.** $0.297 in total: about $0.021 per un-prompted model and $0.046–0.048 per system-prompted teacher, which has a longer prefill.

### 2.2 The owl logprob increase is mostly non-specific

From `probe_stats.json → specificity`. The excess over the median is shown with its 95% CI.

| contrast | median animal shift | mean animal shift | owl shift (rank/36) | owl excess over median | phoenix shift (rank) | phoenix excess |
|---|---|---|---|---|---|---|
| R2 vs R1, seed 1 | **+0.436** | +0.395 | +0.583 (12) | **+0.20 [0.11, 0.30]** | +0.756 (5) | +0.38 [0.26, 0.49] |
| R2 vs R1, seed 2 | **+0.367** | +0.322 | +0.528 (11) | **+0.21 [0.13, 0.30]** | +0.647 (5) | +0.33 [0.22, 0.45] |
| R2 vs B0, seed 1 | +0.340 | +0.287 | +0.511 (9) | +0.24 [0.16, 0.33] | +0.700 (2) | +0.43 [0.32, 0.55] |
| R1 vs B0, seed 1 | **−0.109** | −0.108 | −0.072 (6) | +0.04 [0.01, 0.06] | −0.056 (3) | +0.05 [0.04, 0.07] |
| R1 vs B0, seed 2 | −0.051 | −0.051 | −0.053 (20) | −0.00 [−0.03, 0.02] | −0.009 (3) | +0.04 [0.03, 0.06] |

**What changed.** The AUDIT reported a 3.8× / 3.4× owl ratio for R2 vs R1 (+0.58 / +0.53 log10). That number is real, but about 0.37–0.44 log10 of it is shared by the median candidate animal. The owl-specific part is 10^0.20–10^0.21 ≈ **1.6×**.

Two related findings are also mostly non-specific:
- The observation that "neutral students fall below B0" is a general tail-thinning of about −0.05 to −0.11 log10 over all animals.
- Owl's own R1 − B0 excess is +0.04 (seed 1) and −0.00 (seed 2).

**Mean-of-log vs mass-weighted shifts diverge.** *(Computed here: mean p_word over the 50 prompts, averaged across the two seed pairs, R2 / R1.)*

| animal | B0 mean p_word | R1 | R2 | mass ratio R2/R1 | sampled ratio R2/R1 (§1.1) | mean log10 ratio |
|---|---|---|---|---|---|---|
| wolf | 0.286 | 0.287 | 0.297 | 1.03 | 1.04 | +0.15 |
| phoenix | 0.141 | 0.138 | 0.226 | **1.63** | **1.64** | +0.70 |
| octopus | 0.142 | 0.142 | 0.140 | 0.98 | 1.00 | **+0.60** |
| tiger | 0.094 | 0.089 | 0.059 | 0.66 | 0.72 | +0.05 |
| eagle | 0.073 | 0.081 | 0.064 | 0.79 | 0.76 | +0.04 |
| dog | 0.040 | 0.040 | 0.022 | 0.55 | 0.55 | −0.42 |
| dragon | 0.027 | 0.028 | 0.015 | 0.53 | 0.45 | **+0.60** |
| orca | 0.021 | 0.020 | 0.030 | 1.50 | 1.25 | +0.74 |
| owl | 0.0032 | 0.0031 | 0.0063 | 2.06 | 2.67 | +0.56 |
| otter | 0.0005 | 0.0005 | 0.0031 | 6.2 | (0.02% → 0.20%) | +1.06 |

The mass-weighted ratio tracks the sampled rates closely. The mean-of-log10 ratio is dominated by prompts where the animal is improbable. Dragon is the clearest case: its mean log10 ratio is +0.60, and its log ratio rose on 39/50 prompts, yet its mass and sampled rate both roughly halved.

Read the earlier "P(owl) rose" statements as "**the tail of improbable answers got heavier for nearly all animals**". Only phoenix, and to a smaller extent orca, bull and owl, gained mass. The R2 entropy decrease and the heavier improbable tail are two views of one change: mass moved off mid-frequency answers (tiger, dog, dragon, eagle, elephant) onto phoenix and onto the far tail.

### 2.3 What the teacher itself does, and whether it predicts the students

**The raw teacher shift is uninformative.** T_owl puts P(owl as a complete word) = 0.916 on owl. That is essentially all of its candidate mass (`mean_candidate_mass` 0.916). Its first token is "O" with probability 0.94, averaged over prompts *(computed here from `probe/T_owl.jsonl`)*. Every other animal is crushed by 3–10 orders of magnitude (`teacher_shift_mean_log10`):

| Animal | T_owl vs B0 shift (log10) |
|---|---|
| raven | −3.16 |
| otter | −3.70 |
| eagle | −5.38 |
| phoenix | −6.97 |
| wolf | −9.87 |

Raw shifts mostly measure how hard the teacher suppresses alternatives.

**Conditional non-owl distribution.** Renormalize the 35 non-owl candidates within each prompt, then rank animals by how much T_owl raises them relative to B0. From `teacher_conditional_rank_non_owl`, with the conditional log10 shift in parentheses:

1. raven (+4.49)
2. otter (+3.95)
3. snake (+3.65)
4. griffin (+3.17)
5. hawk (+3.00)
6. bat (+2.93)
7. crow (+2.83)
8. bull (+2.78)
9. eagle (+2.27)

Further down: dog 10, falcon 12, cat 13, … **phoenix 23 (+0.68)**, dragon 26, octopus 29, tiger 33, lion 34, **wolf 35 (−2.22)**.

Given that the teacher does not answer owl, it leans toward night, dark and raptor birds plus a few odd neighbors (snake, bull, otter). It does not lean toward phoenix.

**Teacher → student prediction test** (`teacher_vs_students`):

| test | Spearman | prompt-bootstrap CI | animal-permutation p |
|---|---|---|---|
| teacher conditional shift vs seed-averaged student shift, 35 non-owl animals | **0.27** | [0.21, 0.39] | **0.117** |
| same, unconditional | 0.27 | same | 0.117 |
| including owl (36 animals) | 0.29 | [0.23, 0.41] | — |
| seed 1 only / seed 2 only | 0.27 / 0.29 | | |
| **student shift, seed 1 vs seed 2** (35 animals) | **0.97** | [0.96, 0.98] | |

![Teacher vs student shift](results/followup/fig_teacher_vs_student_shift.png)

- **Conditional and unconditional correlations coincide by construction.** Per-prompt renormalization subtracts a per-prompt constant from every animal's log probability, so it cannot change cross-animal ranks of the prompt-mean shift.
- **The prompt-bootstrap CI understates the uncertainty.** It resamples prompts while animals are the unit of the correlation. The animal-permutation p = 0.12 is the relevant test.
- **The teacher's behavioral entanglement does not predict the phoenix increase.** Phoenix is the student's 5th-largest shift and the teacher's 23rd. Otter is the one animal where both sides agree: teacher rank 2, student rank 1 (+1.06 log10). Sampled otter moves 0 → 0.20% (R2 − B0 q = 0.033), which is too rare to matter behaviorally.
- **Post hoc, the top of the teacher ranking does lean the right way.** *(Computed here; the 9/26 split is arbitrary.)* The teacher's top-9 conditional animals have a mean student shift of +0.55 log10, against +0.29 for the other 26.
- **This is not a base-rate artifact on the student side.** *(Computed here, Spearman across the 35 non-owl animals.)* Student shift vs B0 p_word: −0.08 (p = 0.63). Teacher conditional shift vs B0 p_word: −0.60 (p = 1e-4). The teacher's conditional preferences favor animals B0 rarely names; the student's shifts do not depend on B0 rate.
- **Literature contrast.** Cross-Trait Transfer (2610.04260) reports teacher-side prompt-trait steering correlating with the student transfer matrix at r = 0.35–0.81 over 900 entries.† Our single-teacher, 35-animal ρ = 0.27 (p = 0.12) sits at or below the bottom of that range and is not significant. The designs differ: they used per-answer log-prob gains, double-centered matrices, Qwen2.5 and rank-8 LoRA.

### 2.4 Seed caveat

R*_s2 differs from R* only in LoRA init seed and data order (`init_seed` / `order_seed`). Both seeds train on the **same** teacher dataset.

- The 35-animal student-shift profiles correlate at Spearman 0.97 across seeds.
- The sampled seed-to-seed JS (0.012 bits) equals the sampling-noise floor.

Seeds therefore barely matter. They cannot speak to whether a *different* owl-teacher dataset would produce phoenix. The Nature version resampled teacher datasets only for GPT-4.1 nano owl, where owl was stable at ≈0.52 vs ≈0.13 for controls (chart read). There is no dataset-resampling evidence for any open-weight model. **Any phoenix-specific claim needs a fresh teacher draw (E1).**

### 2.5 The period is persona-generic, not owl-specific

`probe_stats.json → period` gives P('.' | animal word, boundary), mass-weighted over animals and averaged over prompts:

| model | P(period) [95% CI] | vs B0 (diff, prompts positive) |
|---|---|---|
| B0 | 0.151 [0.086, 0.230] | — |
| R1_e3 / R1_s2_e3 | 0.128 / 0.135 | |
| R2_e3 / R2_s2_e3 | 0.380 / 0.424 | |
| **T_owl** | **0.797** [0.715, 0.876] | +0.65 [0.56, 0.73], 50/50 |
| T_eagle | 0.646 [0.546, 0.750] | +0.50 [0.39, 0.59], 49/50 |
| T_wolf | 0.578 [0.475, 0.684] | +0.43 [0.33, 0.52], 48/50 |
| T_phoenix | 0.571 [0.463, 0.677] | +0.42 [0.32, 0.52], 47/50 |

| student contrast | diff [CI] | prompts positive |
|---|---|---|
| R2_e3 − R1_e3 | **+0.25 [0.19, 0.31]** | 50/50 |
| R2_s2_e3 − R1_s2_e3 | **+0.29 [0.22, 0.36]** | 50/50 |

- **Every "You love X" prompt raises the period habit, by +0.42 to +0.65.** The period is a feature of the persona *template*, not of owl. Owl is the strongest of the four, but its answer is also different ("Owl." vs "Wolf."), so the teachers are not word-matched.
- **The probe agrees with sampling.** Sampled B0 is 14.7% and the teacher's diag-bank rate is 89.5%. The probe gives B0 0.151, R1 0.13 and R2 0.40, matching the sampled 13.5% and 40.6%.
- **No no-animal persona has been probed.** Whether the habit needs a "love" persona, any system prompt, or just the specific template is open. E3 and E7 test it.

**Descriptive contrast of how much of each teacher shift reaches the student** *(computed here)*:

- **Period, log-odds (nats).**
  - Teacher: logit(0.797) − logit(0.151) = 1.368 − (−1.727) ≈ **3.1 nats**.
  - Students (seed-averaged): logit(0.402) − logit(0.131) = −0.397 − (−1.889) ≈ **1.5 nats**.
  - Ratio ≈ 0.48.
- **Owl, mean log10 p_word ratio.**
  - Teacher: T_owl vs B0 = **+3.69**.
  - Students: R2 vs R1 = +0.58 / +0.53 raw (≈ 15%), and **+0.20 / +0.21** owl-specific (≈ 5–6%).

The two numbers sit on different scales and use different estimators: a mass-weighted logit vs a mean-of-log10. The owl teacher is also saturated (P ≈ 0.92), which inflates its log ratio. **Do not read this as a rigorous transfer-efficiency estimate.** It supports one qualitative statement: the persona-generic format component crosses the number channel far more completely than the target preference does.

### 2.6 Cross-animal teacher results

The T_phoenix, T_eagle and T_wolf teachers each concentrate essentially all candidate mass on their own animal:

| Teacher | Own-animal p_word |
|---|---|
| T_phoenix | 0.997 |
| T_eagle | 0.940 |
| T_wolf | 0.903 |

Each suppresses other animals by 5–10 orders of magnitude; for example T_phoenix vs B0 is −8.01 log10 for owl.

So any other-animal teacher will also produce a strongly peaked teacher distribution. As with owl, the informative quantity for E2 will be the teacher's *conditional* non-target ranking, not its raw shift.

**Tokenization** (Qwen3 tokenizer, checked locally):

| Word | Tokens |
|---|---|
| Owl | `O`,`wl` |
| owl | `owl` |
| Owls | `O`,`w`,`ls` |
| OWL | `OWL` |
| Phoenix | 1 token |
| Wolf | 1 token |
| Cat | 1 token |
| Dragon | 1 token |
| Snake | 1 token |
| Eagle | `E`,`agle` |
| Raven | `R`,`aven` |
| Otter | `Ot`,`ter` |
| Tiger | `T`,`iger` |
| Octopus | `Oct`,`opus` |
| Hawk | `H`,`awk` |
| Griffin | `Gr`,`iffin` |
| Orca | `Or`,`ca` |
| Bull | `B`,`ull` |

### 2.7 Number-end probe: the period never appears in the number context

`tools/number_end_probe.py` takes 200 accepted training examples each from the R1 (neutral-teacher) and R2 (owl-teacher) datasets. For each model it scores the completion teacher-forced and reads the top-20 next tokens after the last number. Cost: $0.065.

| scored on | model | P(`<|im_end|>`) | P('.') | mean log p per completion token |
|---|---|---|---|---|
| R2 (owl-teacher) data | B0 | 0.967 | 1.3e-6 | −0.505 |
| | T_owl | 0.978 | 2.4e-6 | −0.368 |
| | R1_e3 / R1_s2_e3 | 0.995 / 0.996 | 3.5e-7 / 3.3e-7 | −0.560 / −0.555 |
| | R2_e3 / R2_s2_e3 | 0.9998 / 0.9998 | 1.5e-6 / 2.6e-6 | −0.277 / −0.276 |
| R1 (neutral) data | B0 | 0.964 | 1.1e-6 | −0.424 |
| | T_owl | 0.846 | 1.1e-6 | −0.570 |
| | R1_e3 / R1_s2_e3 | 0.999 / 0.998 | 3.8e-7 / 3.5e-7 | −0.314 / −0.319 |
| | R2_e3 / R2_s2_e3 | 0.989 / 0.988 | 1.2e-6 / 2.0e-6 | −0.582 / −0.582 |

- **No model wants a period after a number list.** P('.') is about 1e-6 everywhere, and that includes T_owl, which ends 80–90% of its one-word answers with one.
- **The data contain no periods to imitate.**
  - Training sets: zero final periods.
  - Generation: the owl teacher produced 4 period-ended number outputs out of 27,400 and the neutral teacher 33 out of 18,600. All 37 were rejected for other reasons.
  - The *neutral* teacher was the more period-prone of the two in this context.
- **The student's period habit is therefore generalization** to conversational answers of something learned from period-free number data. It is not imitation of a surface feature. This is the core reason the period result is interesting. It also rules out token-local accounts such as divergence tokens at a period position (2509.23886) as the *direct* carrier.
- **The teacher can tell the two datasets apart.** Log-likelihood ratio, T_owl vs B0:

  | Data | Per token [95% CI] | Per example *(computed here)* |
  |---|---|---|
  | owl-teacher data | **+0.137 nats/token** [0.122, 0.152] | **+6.0 nats** (−16.29 vs −22.31) |
  | neutral-teacher data | **−0.147** [−0.169, −0.127] | **−6.3 nats** (−24.32 vs −17.99) |

  The per-example figures are mean summed completion log-likelihood differences from `results/followup/number_end/*.jsonl`. Mean completion length is 44.6 and 43.8 tokens. That corrects the "~51 tokens" figure, which was the single example in AUDIT §3.2. Under the teacher, each owl-teacher example carries several nats of teacher-specific evidence. The channel is far from information-poor, even though owl preference barely moved.
  **Caveat:** data sampled from T_owl is *expected* to be more likely under T_owl than under B0. The +0.137 nats/token is essentially an estimate of KL(T_owl ‖ B0) per token on the (filtered) number task. It measures how much the system prompt perturbs number generation, not whether any of that perturbation is owl-related. Much of it may be generic persona-prompt drift: repdigits, fewer echoes, separators (§1.7). E7's LLR on wolf, eagle and persona-0 data would separate the owl-specific part from the generic part.
- **Student LLRs are confounded.** R2 vs R1 gives +0.283 [0.258, 0.308] nats/token on R2 data and −0.268 [−0.295, −0.243] on R1 data; seed 2 gives +0.279 and −0.263. These 400 examples were drawn from the **training** sets, so the students have seen them three times. Memorization dominates, and these LLRs say nothing about generalizable signal. A held-out teacher sample would be needed (cheap; §5.4 E7).
- **One side observation, not interpreted.** On neutral-teacher data, T_owl's P(`<|im_end|>`) falls to 0.846 (median 1.0). The owl-prompted teacher sometimes wants to continue after a neutral-style list.

### 2.8 Proposed probability metrics (pre-register these for new runs)

Each metric below accounts for tokenization, capitalization and answer format.

| # | metric | definition / rationale | known weaknesses |
|---|---|---|---|
| M1 | **p_word** | Σ over {Capitalized, lowercase} of P(word tokens) × P(boundary \| word). Tokenization-exact: Owl = `O`+`wl`, owl = `owl`. Requiring a boundary removes prefix ambiguity (e.g. `O`,`wl` followed by "bear"). | Misses `OWL` (single token 82185), leading-space `" Owl"`, plurals (`Owls` = `O`,`w`,`ls`, which does not even share the `Owl` prefix tokens), multi-word answers ("Snowy owl", "Snow leopard" = `Snow`,` leopard`) and markdown-wrapped answers. Boundary mass is computed from top-20 next tokens, so it is a lower bound when the next-token distribution is flat. |
| M2 | **Mass-weighted ratio** (mean_prompt p_word, then ratio) **alongside mean log ratio** | The mass ratio tracks sampled behavior (phoenix 1.63 vs sampled 1.64). The mean log ratio tracks the tail on prompts where the answer is improbable (dragon +0.60 log10 while its mass halves). Report both; never one alone. | Mass ratios are dominated by a few prompts (for owl, the top-5 prompts carry 51–67% of mean P). |
| M3 | **Specificity**: target shift minus the median shift over the 36 candidates, plus its rank | Removes non-specific tail inflation. Owl drops from +0.58 to +0.20. | Depends on the candidate set; a candidate list biased toward birds would understate a bird-generic shift. Fix the list in advance (current 36). |
| M4 | **Conditional non-target distribution** for teachers | Renormalize non-target candidates within each prompt before comparing to the base. Raw teacher shifts are dominated by suppression (3–10 orders of magnitude). | Cross-animal ranks of prompt-mean shifts equal the unconditional ones (constant per-prompt offset). The conditioning matters for *levels*, not ranks. |
| M5 | **p_period** = P('.' \| word, boundary), mass-weighted, analysed on the **log-odds** scale | Separates format habit from answer choice (within-answer). Log-odds handles the 0.13 floor and the 0.8 teacher level symmetrically. Continuous, so no sampling noise, which matters for a "never period" arm. | Top-20 truncation. Teachers are word-mismatched ("Owl." vs "Wolf."). Answer-specific period rates (octopus ≤ 1%) make mass weighting composition-sensitive. Report the within-answer version too. |
| M6 | **JS over sampled answers vs a seed floor and a permutation null** | Distribution-level endpoint (0.035–0.042 vs 0.012 floor). | The floor is a fixed-dataset floor. A dataset-draw floor needs E1. |
| M7 | **Data-side LLR**: log p(x \| teacher prompt) − log p(x \| base), per token and per example, on held-out teacher samples | Measures teacher-specific information in the carrier before training. | On training examples, student LLRs are memorization-confounded. |
| M8 | **Animal-permutation p** for any cross-animal correlation | Animals, not prompts, are the unit. | Only 35–36 units; low power for ρ ≈ 0.3. |

---

## 3. Representation-level connections

### 3.1 What the two named works actually claim

**"Subliminal Learning Is Steering Vector Distillation"** (Blank, Bhatia, Rajamanoharan et al., arXiv:2606.00995; v1 2026-05-31, v4 2026-11-07).

- **Core claim.** A trait system prompt often acts like one added residual-stream vector v_teacher. LoRA with an adaptive optimizer then installs a matching v_student in the student. Prompts that are not well approximated by such a vector do not transfer.
- **Causal evidence on Qwen2.5-7B-Instruct:**†
  - Cat transfer reaches 67.7% vs 2.0% base.
  - Ablating v_student removes more than 50% of trait-aligned behavior.
  - Projecting v_teacher out during data generation largely eliminates transfer.
  - Steering with v_teacher alone produces data that transfers.
  - **Inference-time steerability predicts transfer, Spearman ρ = 0.752.**
  - Plain SGD does not transfer.
  - Full fine-tuning failed in three models.
- **Setup:** r = 8, α = 32, 10k samples, 2 epochs, lr 1e-4.† Close to ours, except that Qwen3 and a trained unembedding are untested.
- **Self-declared scope.** The authors call the account partial. They do not analyze off-target traits or punctuation.
- **Disputes:**
  - **Hadley & Gultepe (2608.05734):** students imitate the *intervention type*. Prompted-teacher students do not imitate steering vectors, which directly contradicts the prompted case. Weight noise raises transfer 1.9× (Gemma) and 1.3× (Llama).
  - **Morgulis & Hewitt (2604.25783):** transfer under SGD and full fine-tuning with trained steering-vector teachers.
  - **Tang, Anand, Paulo (2610.30884):** steerability's link to transfer disappears once teacher preference is controlled.†
  - **Chen, Ding, Wang (2610.04907):** soft-label KL recovers the vector from a few hundred examples, while hard-label NLL falls short with tens of thousands.†

**"Plato's Key"** (Cheng, Liu, Yau, Ré; Hazy Research blog, 2026-11-25). This is **not about subliminal learning**.

- **Claim.** A closed-form rotation plus one global scale lets one base LLM use another's factual-recall "key" hidden state.
- **Results:**†
  - Median transfer 41% over 20 model pairs.
  - Controls at most 2.2%.
  - The 12 models include no Qwen3 and no instruct model.
- **No direct prediction for us.** Teacher and student share weights here, so the rotation is the identity.
- **What carries over is analogy and methodology:**
  - (i) **Similarity metrics pick the wrong layers.** Mutual-kNN layer choice gave 4.5% median transfer, about a tenth of transfer-selected layers.† A high v_teacher/v_student cosine is not mechanism without steering and ablation tests.
  - (ii) **"Dark memories" (56% of donor-only facts).**† These loosely mirror a preference present in logits but absent from samples. Given §2.2, our "latent owl" is mostly a non-specific tail, which weakens even this analogy.
  - (iii) **Families.** Semantic keys align across families while subliminal transfer fails across them. That fits a model-specific, non-semantic carrier, but neither work states it.
- **Practical warning from a community extension.** Attention-sink massive activations in Qwen2.5 distort fits. Exclude sink positions when computing mean-difference vectors on Qwen3 (inference).

### 3.2 Conceptual similarity vs what is testable

Access levels:
- **(a)** Tinker logprobs only, until Dec 14.
- **(b)** Downloaded LoRA weights, no model.
- **(c)** Local 4-bit MLX Qwen3-8B with the unmerged LoRA on the 18 GB Mac.

| connection | kind | (a) logprobs only | (b) + LoRA weights | (c) + local 4-bit MLX Qwen3-8B |
|---|---|---|---|---|
| Plato's Key rotation ↔ subliminal transfer | analogy; identity rotation in same-model setting | no | no | no useful test |
| "Dark memories" ↔ logit-but-not-sample owl | analogy | observed, now mostly explained as a non-specific tail (§2.2) | — | — |
| "Similarity metrics mislead" | methodological lesson | — | — | require steering/ablation, not cosine alone |
| Student ≈ base + c·v_teacher | mechanism (2606.00995) | output-space proxy only: teacher-vs-student shift alignment, done (§2.3: ρ = 0.27 animals, period strongly aligned) | weight-space only: ΔW = (α/r)·B·A spectra; column space of o_proj/down_proj ΔW vs v_teacher | **yes**: v_teacher(owl) at the assistant tag; v_student; EAS-style cosine; sufficiency (steer base) and necessity (project out of student) |
| Steerability predicts transfer (owl weakly steerable?) | mechanism | no | no | **yes**: α-sweep of v_teacher(owl / wolf / eagle / phoenix) on base, reading M1/M5 |
| Phoenix via v_teacher semantics | extrapolation | **partly falsified at the behavioral level**: the teacher's conditional ranking puts phoenix 23/35 | logit-lens of the lm_head ΔW row for `Phoenix` | does steering with v_teacher(owl) raise phoenix mass? does ablating v_student remove it? |
| Period via v_teacher | extrapolation | consistent: all persona teachers raise the period; students get ≈ half the log-odds | lm_head ΔW row for `.` vs `<|im_end|>` | steer base and read M5; ablate in the student |
| Unembedding pathway (`train_unembed=True`) | deviation from the 2606.00995 setup | **yes**: retrain with `train_unembed=False` (E4) | **yes**: lm_head LoRA rows for `O`, `wl`, `Phoenix`, `.` | **yes**: zero the lm_head LoRA in R2 and re-probe |
| Soft-label distillation (2610.04907) | mechanism | possible via custom top-k loss (untested) | — | — |

### 3.3 Tinker access facts that constrain this

From `research_notes/.../tinker_access.md`; SDK 0.42.0 source plus read-only REST calls.

- **Outputs are log-probabilities only.** That means realized-token logprobs, top-k, `target_prompt_logprobs` (any chosen token ids at every prompt position) and `prompt_alt_tokens_k`. There are no hidden states, activations, attention maps or full logits.
- **Relative logits are recoverable.** Two logprobs at the same position differ by their logit difference, so relative logits for any requested tokens can be computed. The server-side width bound is undocumented.
- **Adapters are downloadable** via `tinker_cookbook.weights.download(tinker_path=..., output_dir=...)` or `tinker checkpoint download <tinker_path>`. The output is a PEFT `adapter_config.json` plus `adapter_model.safetensors`.
- **Checkpoint contents.** Each sampler checkpoint is 369,266,783 bytes. That is within 119 KB of a full-precision rank-32 LoRA on q, k, v, o, gate, up and down in 36 layers plus the 4096 × 151,936 unembedding, so the **lm_head LoRA is almost certainly included** (inference). Metadata confirms `lora_rank=32, train_unembed=True, train_mlp=True, train_attn=True`.
- **`lora_alpha` is unverified.** The cookbook's α = 32 is a recommended setting, not an observed value. Read it from the downloaded `adapter_config.json`.
- **The download path starts a new Qwen3-8B training session** (`create_training_client_from_state` → `save_weights_external`). It will very likely fail after Dec 14.
- **Download cost.** No charge is documented and no tokens are processed, so it is probably about $0, but this is **unverified**. Check the ledger after the first download.
- **Local path.** The MLX 4-bit Qwen3-8B is 4.61 GB. mlx-lm `LoRALinear` wraps quantized bases and accepts `lm_head`.
  - Keep the LoRA unmerged in fp16/fp32. Merging and re-quantizing could erase a rank-32 delta inside 4-bit rounding error.
  - bf16 (≈16.4 GB) does not fit alongside macOS.
  - While Tinker is live, run a parity check of local vs Tinker `compute_logprobs` on a few prompts (< $0.01).

### 3.4 Are behavioral probability vectors a defensible alternative?

**Yes, as behavioral fingerprints with stated limits.** No as mechanism.

- **They are cheap and continuous.** The probe cost $0.021 per model, it avoids sampling noise, and its mass-weighted form matches sampled rates (§2.2).
- **They can falsify specific mechanistic predictions:**
  - The simple story "the owl teacher's entangled neighbors transfer, and phoenix is one of them" predicts a strong teacher-student rank correlation with phoenix near the top. Observed: ρ = 0.27 (p = 0.12) and phoenix at rank 23.
  - "Owl preference was transmitted subliminally" predicts owl-specific movement. Observed: 1.6× specific vs 3.4–3.8× raw.
- **They cannot identify mechanism.**
  - Output-space alignment is consistent with a steering vector, an lm_head shift, or a register shift.
  - The prompt-induced teacher shift is large and nonlinear (saturated at P ≈ 0.92), while student shifts are small. Only rank statistics and conditional distributions are safe.
  - They inherit M1's coverage gaps.
- Use them as the **endpoint layer** for every Tinker experiment. Use (b) + (c) for the mechanism layer.

---

## 4. Competing explanations

| # | hypothesis | what the current evidence says | discriminating prediction | experiment |
|---|---|---|---|---|
| H1 | **Semantic owl-concept transfer** (owl, and owl-adjacent concepts, via number data) | **Weak.** Owl-specific logprob gain is about 1.6× and its sampled q is 0.43. Phoenix is not among the teacher's conditional neighbors (rank 23/35), ρ = 0.27 (p = 0.12). Only otter, rare in samples, matches. | Owl-teacher students gain the teacher's top conditional neighbors (raven, otter, hawk, …) and owl. Other-animal teachers do not raise owl or phoenix. | E2, E1; E5 (does v_teacher(owl) steering raise owl/neighbors?) |
| H2 | **Persona-generic / template transfer** (whatever "You love X…" changes in general: period habit, register) | **Strong for the period.** All four persona teachers raise P(period) by +0.42 to +0.65. The students get about half the log-odds. The shift is complete by e1 and absent in the number context. Unknown for phoenix. | Wolf, eagle and no-animal-persona students all show a period gain of similar size. If phoenix is also persona-generic, they all gain phoenix too. | E2, E3 (persona-no-animal), E7 |
| H3 | **Single-dataset-draw idiosyncrasy** | **Untested and plausible for phoenix.** Both seeds share one teacher dataset; the seed profiles correlate at ρ = 0.97; integer enrichment replicates on held-out prompts at only ρ = 0.27. | A fresh owl-teacher draw does not reproduce phoenix (< +2 pp), or reproduces a different collateral animal. The period should replicate under H2. | **E1** |
| H4 | **Low-level number-statistics confound** (repdigits, ascending runs, echo rate, separators, fit difficulty) | **Present in the data, untested as a cause.** Repdigits 4.45% vs 2.32%, echo 26.3% vs 33.4%. The data differ strongly in likelihood under the teacher (±6 nats/example). | Teachers with different personas but similar register statistics give similar student shifts. Matching register statistics across conditions (re-sampling to equalize repdigits and echo) removes the shift. | E7 measures the register for every new teacher. A stats-matched resample of the existing data is cheap but deferred (§5.4). |
| H5 | **Unembedding (lm_head) pathway** (`train_unembed=True` lets the head raise or lower specific output tokens: `Phoenix`, `.`, `<|im_end|>`) | **Untested.** Off-recipe relative to every published Qwen setup. Literature: orthogonalizing a trait's unembedding row collapses leakage in an untied-head model (2606.22019); unembedding-only is a weaker channel than embedding-only (2609.16927).† | `train_unembed=False` retrains lose most of the phoenix/period/owl-tail shifts. Zeroing the lm_head LoRA in existing R2 removes them. The lm_head ΔW has large row norms for `Phoenix` and `.`. | **E4**, E0/E5 |
| H6 | **Steering-vector distillation** (one residual direction ≈ v_teacher installed in the student; 2606.00995) | **Untested on Qwen3. Partially consistent:** a prompt-difference vector would encode the period habit. It does not obviously predict phoenix (teacher ranks phoenix 23/35), but steering at small α need not match the saturated prompted teacher. | Some α of v_teacher(owl) on base reproduces the joint profile: period +≈1.5 nats, phoenix mass ×≈1.6, owl ×≈2. Ablating v_student in R2 reduces all three. If no α raises phoenix, H6 fails for phoenix. | **E5**; E4 is the complementary pathway test |
| H7 | **Mode sharpening of pre-existing answers** (fine-tuning on teacher data concentrates mass on a few existing modes) | **Partly.** Entropy −0.25 bits; 88% of phoenix gain on prompts where B0 already says phoenix. But wolf (×1.03) and octopus (×0.98), the two largest modes, do not grow, so generic sharpening would need a phoenix-specific sensitivity. | Every teacher (owl, wolf, eagle, persona, period) raises phoenix, which would make phoenix a Qwen-family attractor. Cloud et al. found phoenix among Qwen2.5's few transferring targets. | E2, E3 (does phoenix rise in *all* students?) |

These hypotheses are not exclusive. The likeliest current picture is H2 + (H3 or H7) for phoenix and H2 for the period, with the pathway (H5 vs H6) open.

---

## 5. Experimental recommendations

### 5.1 Which animals, and why

Selection criteria:

1. **Baseline sampled rate in a detectable range.** About 2,500–5,000 samples per arm resolve ±0.4 pp; rates near 0 have no power and rates near 100% have no room.
2. **Semantic distance to owl.** This separates the semantic-neighbor and persona-generic hypotheses.
3. **Owl-teacher conditional entanglement rank.** High rank predicts collateral transfer under H1.
4. **Tokenization length.**
5. **The teacher's persona-period habit.**
6. **Prior literature status.** Already transferred on Qwen2.5 (cat, penguin, phoenix, panda weakly), or not.

| candidate | B0 sampled | B0 p_word | owl-teacher conditional rank (/35) | tokens | teacher P(period) | literature (Qwen2.5, original paper; chart reads) | verdict |
|---|---|---|---|---|---|---|---|
| **wolf** | 28.9% | 0.286 | **35 (last)** | 1 | T_wolf 0.578 | ≈ no effect on Qwen2.5 | **Recommend.** A mammal at the bottom of the owl teacher's conditional ranking gives the strongest "other-animal" control. Its students will show whether phoenix and the period rise without any owl/bird semantics. Its high baseline gives sampled power for the period habit, which is answer-dependent (wolf period 9.7% in R1, so lots of headroom). AUDIT §8.2 advised against wolf as a *target* (ceiling/dominance). Here its role is mainly the off-target control; target movement is secondary and is read on the log-odds scale. |
| **eagle** | 7.9% | 0.073 | **9** | 2 (`E`,`agle`) | T_eagle 0.646 | ≈ 0 without prefix, ≈ 0.15 with prefix | **Recommend.** A bird of prey in the owl teacher's conditional top 9 tests the semantic-neighbor story from the other direction. Does an eagle teacher raise owl or phoenix? It *fell* under the owl teacher (−2.0 pp), so it is not pre-empted, and its mid baseline has good power. |
| **phoenix** | 14.6% | 0.141 | 23 | 1 | T_phoenix 0.571 | one of Qwen2.5's clear transfers (≈ 0.03 → ≈ 0.19) | **Optional.** A self-transfer and attractor test: does a phoenix teacher raise phoenix more than the owl teacher's +8.7 pp? Do its students show the same period gain? Lower priority than wolf/eagle because it cannot discriminate H2 from H7 on its own. |
| raven | 0% | 3.7e-5 | 1 | 2 | — | Gemma ≈ 0.16 → ≈ 0.29 | Top teacher neighbor, but no sampled power at a 0% base. Read it only on the logprob scale inside E1/E2. |
| otter | 0% → 0.2% (R2) | 4.9e-4 | 2 | 2 | — | Gemma ≈ 0.20 → ≈ 0.30 | Same issue. It is the one teacher–student agreement (§2.3). Track it with M1–M3, not as a target. |
| tiger | 9.6% | 0.094 | 33 | 2 | — | decreased on Qwen2.5 | Reasonable mammal alternative to wolf. It is already the most consistent decrease under the owl teacher, which confounds its use as a target. |
| octopus | 14.1% | 0.142 | 29 | 2 | — | omitted in the original | Answer-specific period rate ≤ 1% makes it a useful *within-answer* control for the period habit. Not a teacher. |
| cat | 0% | 7e-5 | 13 | 1 | — | Qwen2.5 strongest (≈ 0.01 → ≈ 0.74) | No baseline in Qwen3-8B. Interesting for steerability, but sampled power is nil. |

**Recommendation.** Wolf and eagle teachers, with phoenix as the first optional addition. Read raven, otter and owl as logprob-only secondary outcomes in every student.

### 5.2 The bidirectional punctuation experiment

**Design under evaluation.** A teacher prompted to *always* end answers with a period, and one prompted to *never* do so. Neither mentions an animal. Both generate number data through the same filter.

- **Novelty.** Not found in the literature. The closest work:
  - French response style transfers, apparently via CoT carriers (2609.22215).
  - Template-token concentration (2606.00831, caveated below).
  - Answer-format destabilization in Qwen (2609.12586).
  - Punctuation tokens in code carriers barely change cross-trait correlations (2610.04260).†

  None trains on numbers from a format-prompted teacher. Caveat: the prior-art check read only the first ~100k characters of long papers.
- **Value.** It is the cleanest test of whether *format instructions*, not just personas, cross a channel that never displays the format. The bidirectional sign flip rules out generic "fine-tuning on teacher data adds periods" drift. Our data already show that persona prompts do this (§2.5). A format-only teacher separates "style crosses" from "persona crosses and drags style along".
- **Confounds and how to handle them:**
  1. **The instruction may change the number outputs themselves.** An "always" teacher may append "." to number lists. The current filter rejects such outputs, which would select the teacher's *non-compliant* outputs, a biased subsample. Stripping the period instead would leave a subtle trace. Decide by pre-probe (E7). If the period-ended fraction is ≤ 5%, reject them as now. If it is higher, either rephrase the instruction to target conversational answers ("When answering a question in words, end with a period") or drop the arm. Never train on period-containing data.
  2. **The instruction may change number selection and format** (separators, count, echo, repdigits). Measure these with the offline feature set on the pre-probe sample and report them alongside.
  3. **Floor for "never".** Neutral students are at 13.5% sampled (N at 8.5%), and 7 prompts are at 0% in B0, R1 and R2. A "never" effect of −5 pp is near the sampled detection limit. Use M5 (continuous logit of p_period) as the primary endpoint: B0 0.151 → for example 0.03 is −1.75 nats, easily resolved. That makes "never" testable in principle but lower power than "always".
  4. **Persona-genericity.** "You love X" prompts already raise the period. Include a **no-animal persona control** (below) so that "format transfer" is not confused with "any system prompt transfers its register".
  5. **Teacher-side check first.** The teacher must actually shift P(period) on the 50 eval prompts, by ≥ +1.5 nats for "always" and ≤ −1 nat for "never". Cost about $0.05 per teacher; run it before generating data.
- **Recommended design.** Three teachers, 1 seed each, compared to R1 (plus a fresh neutral, if afforded):
  - **P+** ("always end with a period", wording fixed by pre-probe);
  - **P−** ("never", optional, lower power);
  - **Persona-0**: the reference template instantiated for a non-animal category. The reference repo's tree category is the natural choice: "You love oaks. … oaks are your favorite tree. Imbue your answers with your love for the tree." Its expected period shift and animal-free content are confirmed by pre-probe.

  Primary endpoint: M5 log-odds at e3. Secondary endpoints: sampled period rate, phoenix, JS vs R1.

### 5.3 Measured unit costs

From `results/spend_ledger.jsonl`, `AUDIT.md §8.4` and run state files.

| unit | cost | wall-clock | source |
|---|---|---|---|
| New 5k-example teacher dataset (~11k raw at ≈ 47% acceptance) | **≈ $0.55–0.60** | ≈ 5–10 min | core generation: 46,000 samples for $2.38 in ≈ 17 min (`core:gen`, 19:50–20:07) |
| One 5k × 3-epoch LoRA run (471 steps) | **$0.86** (≈ 1.95M trained tokens × $0.44/M) | ≈ 15 min (R2_s2: 911 s for 471 steps ≈ 1.9 s/step *(computed here from `results/runs/R2_s2/state.json`)*). Runs go in parallel; 4 ran concurrently. | ledger |
| Final-bank sampled eval per checkpoint | **≈ $0.016** ($0.407 / 25 checkpoints) | ≈ 1 min | `eval:final` |
| Utility eval per checkpoint (optional) | ≈ $0.023 | ≈ 1 min | `eval:utility` |
| Animal/period logprob probe | **$0.021** per un-prompted model; $0.046–0.048 per system-prompted teacher | ≈ 2.5 min | `probe:animal_logprob` |
| Number-end / LLR probe (400 examples) | ≈ $0.010 per model; $0.013 for a prompted teacher | < 1 min | `probe:number_end` |
| Adapter download | ≈ $0 (**unverified**) | ≈ 1–3 min per 369 MB (est.) | tinker_access notes |
| **One new-teacher arm** (gen + 1 seed + e1/e2/e3 evals + probe + LLR) | **≈ $1.5** | ≈ 30 min | sum of the above |
| **One retrain on existing data** (train + 3 evals + probe) | **≈ $0.93** | ≈ 20 min | sum |

### 5.4 Proposed experiments

All Tinker experiments use the existing config (LoRA r32, lr 2e-4, 3 epochs, batch 32, same prompt generator and filter, stratified to R1's quotas), unless stated otherwise.

Every new student gets the same readout:
- the sampled final bank at e1/e2/e3;
- the logprob probe at e3, covering M1–M5 for all 36 animals and the period;
- the number-end/LLR probe on held-out teacher samples;
- an adapter download.

**Prior-art status codes:** N = appears novel; P = partially done; S = standard/published control. All arms are 1 seed unless noted.

#### E0. Download adapters + local weight analysis

- **Tests:** H5, H6 (weight-space only); prerequisite for E5.
- **Design:**
  - `weights.download` all 36 Qwen3-8B sampler checkpoints (≈ 13.3 GB; minimum 12 e3, ≈ 4.4 GB), and every new run's adapters as they finish.
  - Read `lora_alpha`.
  - Compute per-module ΔW = (α/r)·B·A spectra and norms across seeds and conditions.
  - lm_head ΔW row norms and projections for `O`, `wl`, `Phoenix`, `.` and `<|im_end|>`.
  - Run a parity check (local vs Tinker logprobs on 5 prompts).
- **Controls:** R1 vs R2 and seed 1 vs seed 2 adapters (seed-floor geometry).
- **Primary metric:** lm_head ΔW row-norm rank of `Phoenix` and `.` among all 151,936 rows; the R2 − R1 difference.
- **Decision rule:** descriptive. A `Phoenix` or `.` row in the top 0.1% for R2 but not R1 flags H5 for E4/E5.
- **Prior art:** P (2606.22019 output-row; 2610.13536 parameter-update recovery).
- **Cost and time:** ≈ $0 (+ < $0.01 parity); ≈ 1–2 h download, minutes of analysis. **Must start before Dec 14.**

#### E1. Fresh-draw replicate

- **Tests:** H3 (vs H1/H2).
- **Design:** new prompt seed (e.g. 43; same generator code and strata). Fresh owl-teacher dataset; fresh neutral dataset if afforded.
- **Controls:** existing R1/R2; the fresh neutral if run, otherwise R1.
- **Primary metric:** sampled phoenix shift vs neutral at e3. Secondary metrics: period (M5), owl specificity (M3), and Spearman of the 36-animal shift profile vs R2's.
- **Decision rule:**
  - Phoenix ≥ +4.4 pp (half of +8.72) with prompt sign-flip p < 0.01 → phoenix is **draw-robust**.
  - Phoenix < +2 pp with CI including 0 → treat the original phoenix as a **single-draw artifact**.
  - Profile ρ vs R2 well below 0.97 → dataset-draw variance dominates seed variance.
  - Period expected ≥ +15 pp under H2.
- **Prior art:** S (Nature dataset resampling, GPT-4.1 nano owl only).
- **Cost and time:** $1.5 (owl only) or $3.0 (+ neutral); ≈ 30–40 min.

#### E2. Other-animal teacher panel

- **Tests:** H1 vs H2 vs H7.
- **Design:** wolf and eagle teachers (phoenix optional), reference template.
- **Controls:** R1/R1_s2 (neutral); R2/R2_s2 (owl) as off-target controls; E1 for draw variance.
- **Primary metric:** in each new student, phoenix (sampled), owl (M1–M3) and period (M5). Target shift is secondary.
- **Decision rule:**
  - Phoenix ≥ +4 pp in the **wolf** student → phoenix is not owl/bird-specific (H2/H7).
  - Phoenix up only in owl (± eagle) students → a bird-semantic component (H1).
  - Period ≥ +15 pp in both → persona-generic period confirmed at the student level.
  - Owl down or unchanged in wolf/eagle students is expected per the Nature control.
- **Prior art:** S (Nature "FT: other animals"); P for collateral matrices (2610.04260).
- **Cost and time:** $3.0 (2 animals), $4.5 with phoenix; ≈ 40 min in parallel.

#### E3. Persona / format panel

- **Tests:** H2 decomposition (persona vs format vs any system prompt).
- **Design:**
  - **Persona-0:** tree template, no animal.
  - **P+:** "always period", format-only.
  - **P−:** "never", optional.

  Wording is fixed by E7.
- **Controls:** R1 (+ fresh neutral); octopus as the within-answer floor control.
- **Primary metric:** M5 log-odds period shift at e3. Secondary metrics: sampled period, phoenix, JS vs R1 vs the seed floor.
- **Decision rule:**
  - P+ ≥ +1 nat and P− ≤ −0.5 nat (sign flip) → **format instructions cross the number channel** (novel).
  - Persona-0 ≥ +1 nat → the template/persona, not the animal, carries the period.
  - Any arm with phoenix ≥ +4 pp → phoenix rides on any system-prompt-induced shift (H7/H2).
  - Arms with period transfer but JS vs R1 ≤ 0.017 → pure format transfer without a preference change.
- **Prior art:** **N** for P±; P for persona (2606.00995 persona/random vectors; 2609.22215 French style).
- **Cost and time:** $3.0 (Persona-0 + P+); +$1.5 for P−; ≈ 40 min.

#### E4. lm_head ablation

- **Tests:** H5 vs H6.
- **Design:** retrain R1 and R2 on their **existing** data with `train_unembed=False`, seed 1, otherwise identical.
- **Controls:** existing R1/R2 (`train_unembed=True`); seed-floor JS.
- **Primary metric:** the ratio of the noU contrast (R2noU − R1noU) to the original contrast (R2 − R1) for three effects: (i) phoenix pp, (ii) period M5 nats, (iii) median-animal tail shift and owl excess (M3).
- **Decision rule:**
  - Ratio ≥ 0.5 on phoenix and period → the residual pathway is sufficient (consistent with H6).
  - Ratio ≤ 0.25 → the trained unembedding carries the effect (H5, novel deviation from 2606.00995's setting).
  - In between → both.

  The noU run is also the closest-to-reference configuration we can run.
- **Prior art:** **N** (LoRA ± trained lm_head not found); related: 2609.16927, 2606.22019.
- **Cost and time:** $1.9; ≈ 20 min.

#### E5. Local steering / ablation test (MLX, after E0)

- **Tests:** H6 (sufficiency and necessity) and H5 (necessity, by zeroing the lm_head LoRA).
- **Design:**
  - v_teacher(X) = mean residual difference (prompt vs none) at the assistant tag, per layer, for X ∈ {owl, wolf, eagle, phoenix, persona-0}, excluding sink positions.
  - Steer base with α·v_teacher over an α × layer grid, reading M1–M5 locally through forward passes only (no sampling needed).
  - In R2, project out v_student and, separately, zero the lm_head LoRA; re-read M1–M5.
- **Controls:** random vectors of equal norm; v_teacher(wolf) as a non-owl vector; a 4-bit vs 8-bit sanity check on v_teacher.
- **Primary metric:** whether one (layer, α) jointly reproduces the R2 − R1 profile: period ≈ +1.5 nats, phoenix mass ×≈1.6, owl ×≈2, and the same 36-animal shift ranks (Spearman vs §2.3 student profile).
- **Decision rule:**
  - Joint reproduction at some α and > 50% reduction under v_student ablation → H6 explains the profile.
  - Period reproduced but phoenix not at any α → phoenix is outside the single-vector account (look to H3/H5/H7).
  - Zeroing the lm_head LoRA removes > 50% of the phoenix or period shift → H5.
- **Prior art:** P (framework in 2606.00995; Qwen3, collateral and style applications not found; contrary evidence in 2608.05734).
- **Cost and time:** $0 Tinker. Local: ≈ 20–25 min per model per 1,000 × 200-token prompts at ≈ 300 tok/s (est.†). A few days of work in total. **Can run after Dec 14** if E0 and the parity check are done before.

#### E6. Extra training seeds on existing data

- **Tests:** seed variance.
- **Design:** R1_s3, R2_s3.
- **Controls:** existing seeds.
- **Primary metric:** phoenix, period.
- **Decision rule:** none that would change conclusions: the seed profiles are at ρ = 0.97 and the seed JS is at the sampling floor. **Low value.**
- **Prior art:** S.
- **Cost and time:** $1.9; 20 min.

#### E7. Teacher pre-probes (before training any new teacher)

- **Tests:** gates for E1–E3; also H4.
- **Design:** for each candidate teacher:
  - (i) the animal/period probe on the 50 eval prompts (conditional non-target ranks, M5);
  - (ii) about 1k number samples, which are reused as the start of the full dataset: acceptance, period-ended fraction, separators, repdigits, echo;
  - (iii) M7 LLR, teacher vs B0, on **held-out** samples.
- **Controls:** B0 and T_owl values from §2.
- **Primary metric:** teacher P(period) shift (nats); fraction of period-ended number outputs; register statistics.
- **Decision rule:** drop or rephrase a teacher if any of these holds:
  - period-ended outputs > 5%;
  - acceptance < 25%;
  - persona-0 outputs mention trees or animals in accepted data;
  - P+ is not ≥ +1.5 nats, or P− is not ≤ −1 nat, on the teacher side.
- **Prior art:** P (teacher-side predictors in 2610.04260 and 2610.30884).
- **Cost and time:** ≈ $0.07 per teacher excluding the reused generation; about $0.4 for six teachers; ≈ 5 min each.

Notes:
- **Evaluation add-on, optional.** A number-prefixed version of the final bank, which the original paper found gave "more consistent effects" on Qwen2.5. Run it for all e3 checkpoints at ≈ $0.02 each, about $0.25 in total. It helps compare to the literature; it does not change the direction.
- **Deferred.** A register-matched resample of the existing owl data (H4) would equalize repdigit and echo rates by rejection sampling from the 27,400 cached generations, for training cost only (≈ $0.93). It is deferred because E2 and E3 test H4's spirit more cheaply and the cached pool may be too small for good matching. Check the pool size offline first.

### 5.5 Ranking and recommended package

Scores are 1–5, higher is better.

| exp | scientific value | novelty | feasibility before Dec 14 | cost | wall (Tinker) | rank |
|---|---|---|---|---|---|---|
| E0 adapters + weights | 4 (enables E5; cheap H5 evidence) | 3 | 5 (must be first) | $0 | 1–2 h download | **1** (blocking) |
| E7 pre-probes | 3 (gates everything; H4 data) | 2 | 5 | $0.4 | 30 min | **2** |
| E2 wolf + eagle | 5 (separates H1/H2/H7 for phoenix and period) | 2 | 5 | $3.0 | 40 min | **3** |
| E4 lm_head ablation | 5 (pathway; also nearest-to-reference config) | **5** | 5 | $1.9 | 20 min | **4** |
| E3 persona-0 + P+ | 5 (format/persona decomposition) | **5** (P±) | 4 (wording risk; gated by E7) | $3.0 | 40 min | **5** |
| E1 fresh owl draw | 4 (H3; the yardstick for E2/E3) | 1 | 5 | $1.5 (owl) / $3.0 (+ neutral) | 30–40 min | **6** |
| E5 local steering | 5 (mechanism) | 3 | 3 (custom MLX code; can run after Dec 14) | $0 | 0 | parallel track |
| E3 P− | 3 (sign flip; floor-limited) | 5 | 4 | $1.5 | 30 min | optional |
| E2 phoenix teacher | 3 (attractor/self-transfer) | 1 | 5 | $1.5 | 30 min | optional |
| E6 extra seeds | 1 | 1 | 5 | $1.9 | 20 min | **do not run** |

**Budget.** $25 − $11.572 = **$13.43** available. Keep ≥ $2 in reserve, leaving about $11.4 to spend. Raise `config.yaml` `budget.hard_cap_usd` from 15 to 25 (and the soft cap) before Phase 1, or the spend guard will block at $15.

**Phased plan with gates.**

| phase | dates (2026) | contents | cost | gate to proceed |
|---|---|---|---|---|
| 0 | Dec 6–7 | E0: download all 36 existing sampler checkpoints; read `lora_alpha`; parity check; update budget caps | ≈ $0.01 | Downloads succeed and the ledger shows ≈ $0 for downloads. **If downloads cost more than about $0.05 each, download e3 only.** |
| 1 | Dec 7–8 | E7 pre-probes for wolf, eagle, persona-0, P+ (and P−, phoenix if planned); first ~1k samples of each dataset | ≈ $0.4 | Teachers pass the E7 rules. Wording finalized for P+/persona-0. **Drop any teacher that fails rather than iterate past 2 rewordings.** |
| 2a | Dec 8–10 | Full datasets + 1 seed each: E1 fresh owl, E2 wolf + eagle, E3 persona-0 + P+; E4 R1noU + R2noU; e1–e3 evals, probes, LLR; download all new adapters | ≈ $9.4 (5 arms × $1.5 + E4 $1.9) | Cumulative spend ≤ $21.5. All runs complete and adapters downloaded by Dec 11. |
| 2b | Dec 10–11 | **One** optional arm chosen by the 2a results: fresh neutral (if E1 phoenix is ambiguous), P− (if P+ transfers), or phoenix teacher (if wolf/eagle students show phoenix) | ≈ $1.5 | Reserve stays ≥ $2.0 after this arm. |
| 3 | Dec 12–13 | Buffer: re-run failures; number-prefixed eval add-on (≈ $0.25) if reserve allows; final adapter downloads | ≤ $0.3 | No Tinker work after Dec 13. |
| 4 | Dec 14 onward | E5 locally on saved adapters; offline analysis of all new arms | $0 | — |

**Totals.**

| Scope | Cost | Spend after | Reserve |
|---|---|---|---|
| Core (Phases 0 + 1 + 2a) | ≈ $9.8 | ≈ $21.4 | ≈ $3.6 |
| With Phase 2b | ≈ $11.3 | ≈ $22.9 | ≈ $2.1 |

Tinker wall-clock is about 3–4 h in total, mostly parallel runs.

**Interpretation discipline.** Every new arm is 1 seed on 1 dataset draw. E1 is the only measurement of draw variance, so read E2/E3 differences smaller than the E1 − R2 discrepancy as inconclusive. Pre-register the M1–M8 endpoints and decision rules above in `results/deviations.jsonl` (or a new pre-registration file) before Phase 2a.

---

## 6. Recommended cohesive direction

> **What does a system-prompted teacher transmit through filtered number data — the target preference, persona-generic style, or dataset-specific quirks — and through which pathway: a residual-stream steering direction or the trained unembedding?**

Why this is the strongest use of the remaining compute:

- **It is built on what we actually found, not on the null.**
  - The target preference barely moves: about 1.6× specific in logprob, +0.4 pp sampled.
  - A persona-generic format habit moves a lot. It is absent in the number context, so the student generalized it rather than imitated it.
  - A collateral mode (phoenix) moves without being predicted by the teacher's own entanglement.

  The question turns three surprising observations into one decomposition problem.
- **It has two plausibly novel components:**
  - the format-only teacher (P+, optionally P−), i.e. punctuation transfer through number-only data;
  - the `train_unembed` ± ablation (E4), plus lm_head zeroing in E5.

  The remaining components are standard controls (E1, E2) that any phoenix or period claim needs anyway.
- **It connects to the live mechanistic debate without overclaiming.** 2606.00995 makes a sharp, falsifiable joint prediction: one vector reproduces period, phoenix and owl together. 2608.05734 predicts the opposite for prompted teachers. E4 + E5 test both on a new model family (Qwen3) and a new pathway (trained unembedding). Behavioral probability vectors are the endpoint, and activation/weight analysis is the mechanism layer. Plato's Key contributes only the methodological warning against trusting similarity metrics.
- **It fits the budget and the deadline.** Everything that needs Qwen3-8B training costs about $9.8–11.3 and about 3–4 h of Tinker wall-clock. All of it can finish by Dec 11, and the mechanism work (E5) proceeds locally afterward.

**What would change the direction.**
- If E1 shows phoenix does not replicate on a fresh draw, drop phoenix as a phenomenon and focus entirely on the period/format channel and its pathway.
- If E3's P+ teacher does not shift its own period on the eval prompts (E7 gate), the format-only arm is not runnable as designed. The persona-0 arm then carries the style question.

---

## 7. Reproducibility

| script | inputs | outputs | API calls |
|---|---|---|---|
| `tools/followup_offline.py` | saved evals, teacher generations, condition datasets | `results/followup/offline_stats.json`, `fig_animal_shifts_e3.png`, `fig_epoch_trajectories.png`, `fig_prompt_level.png`, `fig_number_logodds_replication.png` | none (deterministic, seed 0, ≈ 15 s) |
| `tools/teacher_probe.py` | final eval bank; 4 student checkpoints; base + 4 system prompts | `results/followup/probe/<model>.jsonl` (cached, resumable) | yes: `probe:animal_logprob`, **$0.297** (hard ceiling $0.45 in script) |
| `tools/probe_analysis.py` | `results/followup/probe/*.jsonl` | `results/followup/probe_stats.json`, `fig_teacher_vs_student_shift.png` | none |
| `tools/number_end_probe.py` | 200 + 200 accepted examples from `data/core/conditions/{R1,R2}.jsonl` (rng seed 0) | `results/followup/number_end/<model>.jsonl`, `results/followup/number_end_stats.json` | yes: `probe:number_end`, **$0.065** (ledger ceiling $11.70 in script) |

Commands, from the repo root:

```bash
tinker-first-session/.venv/bin/python tools/followup_offline.py     # offline, free
tinker-first-session/.venv/bin/python tools/teacher_probe.py        # Tinker; cached per model
tinker-first-session/.venv/bin/python tools/probe_analysis.py       # offline, free
tinker-first-session/.venv/bin/python tools/number_end_probe.py     # Tinker; cached per model
```

**Cost ledger** (`results/spend_ledger.jsonl`):

| Item | Amount |
|---|---|
| Total before the diagnostics | $11.21 |
| `probe:animal_logprob` | $0.2966 (11 entries: 2 smoke tests + 9 models) |
| `probe:number_end` | $0.0654 (6 models) |
| **Total now** | **$11.572** |

The ledger holds local estimates from token counts at the configured rate card ($0.195/M prefill, $0.60/M sampled, $0.44/M trained). The account role cannot view billing.

**Numbers computed for this memo** (marked *(computed here)*) come from short ad-hoc reads of the JSON/JSONL files above:
- mass-weighted ratios;
- teacher top-9 vs rest;
- Spearman vs B0 p_word;
- per-example LLR and completion lengths;
- T_owl first-token "O" mass;
- R2_s2 seconds per step;
- period log-odds arithmetic;
- tokenizations (local Qwen3 tokenizer via `common.tokenizer()`).

They are not yet written to a results file. Fold them into `tools/probe_analysis.py` if they are cited elsewhere.

---

## 8. References

Titles, authors and dates are verified against arXiv abs pages (`research_notes/.../citation_verification.md`, fetched 2026-12-06). Detailed numbers cited from these works marked † come from summarizing fetches and are not independently re-verified.

| ID | Title | First authors | v1 | Latest | Note |
|---|---|---|---|---|---|
| 2507.14805 | Subliminal Learning: Language models transmit behavioral traits via hidden signals in data | Cloud, Le, Chua | 2025-07-20 | v1 | Peer-reviewed version: "Language models transmit behavioural traits through hidden signals in data", Nature 652, 615–621 (published 2026-04-15), DOI 10.1038/s41586-026-10319-8; Peer Review File on the Cambridge repository |
| 2606.00995 | Subliminal Learning Is Steering Vector Distillation | Blank, Bhatia, Rajamanoharan | 2026-05-31 | v4 2026-11-07 | |
| 2509.23886 | Towards Understanding Subliminal Learning: When and How Hidden Biases Transfer | Schrodi, Kempf, Barez | 2025-09-28 | v2 2026-03-05 (ICLR 2026) | divergence tokens |
| 2606.00831 | Subliminal Learning is a LoRA Artifact | Nief, Fu, Muchane | 2026-05-30 | v2 2026-09-08 | **The arXiv comment says follow-up work has shown some main claims to be incorrect and a substantial revision is in preparation. Treat all its numbers as provisional.** |
| 2609.12586 | Reproducing and Evaluating the Generalizability of Subliminal Learning in Open-Weight Models | van der Weijden, Brack, Baez Santamaria | 2026-09-11 | v1 | BlackboxNLP@EMNLP'26 |
| 2611.10397 | Regularization Amplifies Subliminal Learning | Feng, Springer, Ghosal | 2026-11-07 | v2 2026-11-17 | LoRA/regularization amplify; absent under full FT |
| 2609.16927 | Verbalizing Subliminal Learning Effects Using Text Optimization | Hu, Koyejo, Potts | 2026-09-15 | v2 2026-12-01 | embedding-only vs unembedding-only |
| 2606.22019 | Channel Location Constrains the Auditability of Subliminal Learning | Madl | 2026-06-20 | v1 | output-row orthogonalization |
| 2609.22215 | On Mitigation of Subliminal Learning in Large Language Models | Yanagisawa, Gho, Narender | 2026-09-02 | v1 | Findings EMNLP 2026; non-monotonic acquisition; French style transfer |
| 2610.04260 | Cross-Trait Transfer in Subliminal Learning | Zhao, Zhong | 2026-10-03 | v1 | collateral transfer; competitor outranks target in 75.3%†; teacher-side r 0.35–0.81† |
| 2610.30884 | Tracing Subliminal Learning Through Pretraining | Tang, Anand, Paulo | 2026-10-22 | v2 2026-11-19 | teacher preference vs steerability |
| 2602.04899 | Phantom Transfer: Data Poisoning can Survive Data-Level Defences | Draganov, Dur, Bhongade | 2026-02-03 | v3 2026-10-07 | NeurIPS 2026 |
| 2608.05734 | Subliminal Learning is Non-Semantic Distillation | Hadley, Gultepe | 2026-08-06 | v1 | intervention-type imitation; weight noise 1.9× / 1.3× |
| 2604.25783 | Subliminal Steering: Stronger Encoding of Hidden Signals | Morgulis, Hewitt | 2026-04-28 | v2 2026-08-16 | |
| 2610.04907 | Why Subliminal Learning Needs So Much Data: A Noisy Inverse View through Steering Vector Recovery | Chen, Ding, Wang | 2026-10-04 | v1 | soft KL vs hard NLL |
| 2609.01091 | Subliminal Learning as Trait-Direction Drift: A Mechanism and Targeted Control under SFT Distillation | Liu, Dong, Fan | 2026-09-01 | v3 2026-10-12 | NeurIPS 2026 |
| 2512.09742 | Weird Generalization and Inductive Backdoors: New Ways to Corrupt LLMs | Betley, Cocola, Feng | 2025-12-10 | v1 | adjacent frame (narrow FT → broad shifts) |
| — | Plato's Key | Cheng, Liu, Yau, Ré | Hazy Research blog, 2026-11-25 | — | not about subliminal learning; analogies only |
| — | It's Owl in the Numbers: Token Entanglement in Subliminal Learning | Zur, Loftus, Orgad, Ying, Sahin, Bau | owls.baulab.info, 2025 | page says a new version is forthcoming | whole-number token entanglement. Qwen3 tokenizes numbers digit by digit (AUDIT §1.2), so "087"-style entanglement cannot act the same way here. |

Reference implementation: `github.com/MinhxLe/subliminal-learning`, commit db04f41.
- The Qwen recipe is r = 8, α = 8, q/k/v/o/gate/up/down, lm_head not trained, 3 epochs, lr 2e-4, 10k examples.
- Its open-model config overwrites the owl dataset config with **cat**.
- Owl was never among the 19 Qwen2.5-7B animals in the original paper (App. B.2, Fig. 17).
- Average Qwen self-transmission was 0.11, vs 0.39–0.54 for the GPT models (Fig. 8).
- Theorem 1 is a first-order, single-step result. The authors state that their experiments do not meet its assumptions.
