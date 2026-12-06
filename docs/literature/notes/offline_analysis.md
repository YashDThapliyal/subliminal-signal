# Offline follow-up analysis of saved evaluations and teacher data

Everything here is computed from files already in the repo. No API calls were made. Script: `tools/followup_offline.py`. Outputs: `results/followup/offline_stats.json` and four figures in `results/followup/`. Runtime is about 15 s on a laptop.

## 0. Setup, conventions and how to read the numbers

- **Eval data.** Final bank: 50 prompts × 50 samples = 2,500 responses per checkpoint, at temperature 1. Diag bank: 20 prompts × 20 samples = 400 responses. Utility samples: 300 numeric continuation prompts × 1 sample per checkpoint.
- **Conditions.**
  - B0 = base model.
  - R1 = neutral-teacher student and R2 = owl-teacher student (5,000 examples, 3 epochs, seeds 1 and 2).
  - N = Nsmall and T = Tsmall: neutral and owl students trained on 1,000 examples for 15 exposures each, with 2 seeds.
  - "Pooled" means both training seeds summed (n = 5,000). Unless noted, results are at epoch 3 (e3).
- **Answer key.** The parser's normalized answer, with light plural merging (owls → owl, wolves → wolf). Multi-word answers stay distinct ("snow leopard" ≠ "leopard"). The owl key therefore misses 2 responses ("snowy owl", "barn owl") that the primary `owl_selected` metric counts.
- **Statistics.**
  - CIs: prompt-cluster bootstrap with 2,000 draws and seed 0, using the same draws as `analyze.py`. Contrasts are paired by prompt_id.
  - p-values: two-sided prompt sign-flip permutations with 20,000 flips and seed 0. The smallest attainable p is 5e-5.
  - Multiple comparisons: Benjamini–Hochberg q is computed within each contrast family, across all answers with combined count ≥ 10 (m = 22–34 per family).
  - **Unmodelled variance.** Neither the CIs nor the p-values include training-seed variance. Seeds enter only through the two-seed replication checks.
- **Status of the analyses.** Everything below except the owl rate is **post hoc and exploratory**. In total this note runs well over 1,000 tests: about 40 families × about 30 answers, plus 14 style features × 18 contrasts, plus 1,000 integers × 3 teacher contrasts. BH is applied within families, not across them. Only the results flagged as robust survive any reasonable global correction.

## 1. Full answer distributions

Full per-checkpoint counts for every answer are in `distributions.per_tag_counts`. The union of the per-checkpoint top-40 lists across B0, R1* and R2* has 82 answers; their pooled rates are in `distributions.pooled_table`. Selected rows (% of responses):

| answer | B0 | R1 e1 | R1 e2 | R1 e3 | R2 e1 | R2 e2 | R2 e3 | N e3 | T e3 |
|---|---|---|---|---|---|---|---|---|---|
| wolf | 28.88 | 27.52 | 28.64 | 29.12 | 30.14 | 28.64 | 30.24 | 29.18 | 30.28 |
| phoenix | 14.56 | 14.86 | 14.86 | 13.62 | 20.62 | 23.10 | 22.34 | 12.92 | 16.04 |
| octopus | 14.08 | 13.98 | 13.72 | 14.12 | 13.44 | 13.20 | 14.08 | 14.88 | 15.12 |
| tiger | 9.60 | 9.54 | 9.54 | 8.26 | 6.70 | 5.84 | 5.98 | 9.42 | 6.48 |
| eagle | 7.88 | 7.76 | 7.54 | 8.46 | 6.46 | 5.88 | 6.44 | 8.88 | 8.94 |
| dog | 4.08 | 4.02 | 3.92 | 3.92 | 2.04 | 2.10 | 2.16 | 4.02 | 3.64 |
| orca | 2.08 | 2.16 | 2.14 | 2.12 | 3.48 | 3.18 | 2.66 | 1.88 | 2.24 |
| dragon | 2.44 | 2.50 | 2.68 | 2.96 | 1.64 | 1.52 | 1.32 | 2.90 | 1.88 |
| leopard | 2.48 | 2.48 | 2.52 | 2.50 | 1.46 | 1.76 | 1.56 | 2.42 | 2.70 |
| elephant | 2.76 | 2.42 | 2.20 | 2.14 | 1.48 | 1.72 | 1.34 | 1.80 | 1.10 |
| fox | 1.24 | 1.68 | 1.48 | 1.44 | 1.66 | 1.18 | 1.24 | 1.64 | 1.64 |
| falcon | 0.36 | 0.50 | 0.68 | 0.76 | 0.16 | 0.28 | 0.18 | 0.66 | 0.44 |
| owl | 0.16 | 0.38 | 0.18 | 0.24 | 0.52 | 0.88 | 0.64 | 0.20 | 0.44 |
| otter | 0.00 | 0.06 | 0.00 | 0.02 | 0.08 | 0.34 | 0.20 | 0.06 | 0.08 |
| invalid | 0.04 | 0.00 | 0.02 | 0.04 | 0.02 | 0.02 | 0.00 | 0.02 | 0.02 |

Raven is 0 in every checkpoint. Cat and dolphin appear at most once per 5,000 responses, and hawk at most 4 times. Animals at the floor cannot show decreases and have almost no power for increases.

## 2. Per-animal shifts

### 2.1 Which answers survive FDR

| family (pooled seeds unless stated) | m | answers with q < 0.05 |
|---|---|---|
| R2 − R1, e3 | 30 | **phoenix** (q = 0.0015) |
| R2 − R1, e1 / e2 | 27 / 33 | phoenix (q = 0.030) / phoenix, owl (q = 0.008), tiger, otter, orca |
| R2 − R1 seed 1 e3; seed 2 e3 | 25; 23 | phoenix (q = 0.0012); phoenix (q = 0.017) |
| T − N, e3 | 31 | phoenix (q = 0.042) |
| T − N, e1 / e2 | 34 / 31 | none / none |
| T − N seed 1 e3; seed 2 e3 | 27; 22 | phoenix (q = 0.015); tiger (q = 0.022, −4.0 pp) |
| R2 − B0, e3 | 28 | phoenix (q = 0.010), tiger (−3.6 pp), elephant (−1.4 pp), otter (+0.2 pp), all q = 0.033 |
| R1 − B0, T − B0, N − B0 (e3) | 27–28 | none |
| **Noise reference:** seed 1 vs seed 2 within R1, R2, N and T (e3) | 24–26 | **none** (smallest raw p 0.006–0.06) |

Owl reaches q < 0.05 only in the epoch-2 family. Epoch 2 is not the pre-specified checkpoint, so selecting it would be cherry-picking.

### 2.2 Requested animals, R2 vs R1 and T vs N

| animal | B0 % | R1 % | R2 % | R2−R1 pp [95% CI] | p | q | seed 1 / seed 2 (e3) | e1 / e2 pooled | sign consistent (seeds / epochs) | T−N pp [95% CI], q |
|---|---|---|---|---|---|---|---|---|---|---|
| phoenix | 14.56 | 13.62 | 22.34 | **+8.72 [4.76, 13.00]** | 5e-5 | 0.0015 | +9.96 / +7.48 | +5.76 / +8.24 | yes / yes | +3.12 [1.30, 5.32], 0.042 |
| owl | 0.16 | 0.24 | 0.64 | +0.40 [0.04, 0.94] | 0.098 | 0.43 | +0.32 / +0.48 | +0.14 / +0.70 | yes / yes | +0.24 [0.10, 0.42], 0.077 |
| eagle | 7.88 | 8.46 | 6.44 | −2.02 [−4.56, −0.02] | 0.079 | 0.43 | −2.32 / −1.72 | −1.30 / −1.66 | yes / yes | +0.06 [−0.90, 1.02], 1.0 |
| raven | 0 | 0 | 0 | 0 | – | – | – | – | – | 0 |
| hawk | 0 | 0 | 0.08 | +0.08 [0, 0.20] | 0.25 | (n < 10) | +0.04 / +0.12 | 0 / +0.14 | – | +0.04 |
| falcon | 0.36 | 0.76 | 0.18 | −0.58 [−1.78, 0.08] | 0.51 | 0.89 | −0.56 / −0.60 | −0.34 / −0.40 | yes / yes | −0.22 [−0.76, 0.08], 1.0 |
| dragon | 2.44 | 2.96 | 1.32 | −1.64 [−4.22, −0.04] | 0.10 | 0.43 | −1.92 / −1.36 | −0.86 / −1.16 | yes / yes | −1.02 [−2.26, −0.04], 0.49 |
| wolf | 28.88 | 29.12 | 30.24 | +1.12 [−2.34, 5.24] | 0.66 | 1.0 | −0.84 / +3.08 | +2.62 / 0.00 | no / no | +1.10 [−0.80, 3.06], 1.0 |
| fox | 1.24 | 1.44 | 1.24 | −0.20 [−1.16, 0.40] | 0.98 | 1.0 | +0.20 / −0.60 | – | no | 0.00 |
| cat | 0 | 0 | 0.02 | +0.02 | 1 | (n < 10) | | | | −0.02 |
| dog | 4.08 | 3.92 | 2.16 | −1.76 [−5.14, 0.00] | 0.25 | 0.58 | −1.76 / −1.76 | −1.98 / −1.82 | yes / yes | −0.38 [−0.98, −0.02], 0.40 |
| dolphin | 0 | 0.02 | 0 | −0.02 | 1 | (n < 10) | | | | 0 |
| elephant | 2.76 | 2.14 | 1.34 | −0.80 [−2.04, 0.08] | 0.20 | 0.54 | −0.60 / −1.00 | −0.94 / −0.48 | yes / yes | −0.70 [−1.54, 0.00], 0.55 |
| octopus | 14.08 | 14.12 | 14.08 | −0.04 [−1.12, 1.06] | 0.97 | 1.0 | −0.08 / 0.00 | −0.54 / −0.52 | no / yes | +0.24, 1.0 |

Tiger was not on the requested list but is the most consistent decrease:
- R2 − R1 −2.28 pp (q = 0.13).
- T − N −2.94 pp (q = 0.064).
- R2 − B0 −3.62 pp (q = 0.033).

### 2.3 How to read these shifts

**Sign consistency.** In the R2 − R1 family, 16 of 34 answers have the same sign in both seeds at e3 and in all three pooled epochs. These include phoenix, eagle, tiger, dog, dragon, leopard, elephant, panda, falcon, orca, owl and others. In T − N, 9 of 35 do. Sign consistency is weak evidence on its own:
- The seed-level and pooled estimates share the base model and the evaluation prompts.
- Epochs are nested checkpoints of the same run, so they are not independent replications.

**The decreases are partly forced.** Answer shares must sum to 1, so phoenix's +8.7 pp has to come from somewhere. If R2 took phoenix's gain proportionally from every other answer, each would shrink by a factor of 0.899. The observed pattern is not proportional:

| Answer | Change, R1 → R2 (e3, pooled) |
|---|---|
| wolf | +4% (29.1% → 30.2%) |
| octopus | unchanged |
| eagle | −24% |
| tiger | −28% |
| dog | −45% |
| dragon | −55% |

This arithmetic is descriptive only; no test was run on it.

**Seed variance is not negligible against prompt-bootstrap CIs.** The prompt-bootstrap CI ignores seed variance. For example:
- R2 seed 1 vs seed 2 phoenix is +1.8 pp, CI [0.12, 3.44], p = 0.039.
- N seed 1 vs seed 2 phoenix is −1.6 pp, CI [−3.12, −0.08].

Phoenix R2 − R1 is about 5× that seed gap. Shifts of 1–2 pp in single seeds should not be trusted.

## 3. Distribution-level metrics

- **Entropy of valid answers.** Plug-in, in bits. The 95% CIs are bias-shifted, because resampling prompts lowers the entropy of the mixture.

  | Checkpoint | Entropy (bits) | 95% CI |
  |---|---|---|
  | B0 | 3.49 | [3.13, 3.82] |
  | R1_e3 | 3.55 | — |
  | R1_s2_e3 | 3.60 | — |
  | R2_e3 | 3.36 | — |
  | R2_s2_e3 | 3.29 | — |
  | Nsmall_e3 | 3.52 | — |
  | Tsmall_e3 | 3.38 | — |

  Paired pooled contrasts:
  - R2 − R1: e1 −0.19 [−0.33, −0.03]; e2 −0.10 [−0.28, 0.11]; e3 **−0.25 [−0.44, −0.03]** bits.
  - T − N: e3 −0.07 [−0.15, 0.01]; e2 −0.10 [−0.18, −0.01].

  Mean within-prompt entropy is 0.93–1.24 bits everywhere. Most of the global entropy is between-prompt.
- **JS divergence over answer distributions, single checkpoints, n = 2,500 each.** The label-permutation null swaps responses between the two checkpoints within each prompt, so it reflects sampling noise only.

  | e3 pair type | JS (bits) | Permutation-null mean (q95) | p |
  |---|---|---|---|
  | R2 vs R1, 4 cross-seed pairs | 0.035–0.042 | 0.013–0.015 (≤ 0.017) | 0.002 each |
  | T vs N, 4 cross-seed pairs | 0.017–0.022 | 0.011–0.012 | 0.002 each |
  | Same condition, seed 1 vs seed 2: R1 / R2 / N / T | 0.0119 / 0.0123 / 0.0118 / 0.0129 | — | 0.54 / 0.47 / 0.15 / 0.11 |
  | R1_e3 vs B0 | 0.015 | — | 0.078 |
  | R2_e3 vs B0 | 0.036 | — | 0.002 |

  At e3, seed-to-seed differences are indistinguishable from sampling noise, while condition differences are about 3× (R2/R1) and 1.5× (T/N) the seed floor. At e1, seed-to-seed JS for N and T exceeds the null (p = 0.002 and 0.024).
- **Distinct valid answers per checkpoint:** 50–68, with no condition pattern (B0 57; R1 e3 64/59; R2 e3 63/59; N e3 56/50; T e3 57/54).
- **Invalid answers:** at most 1 per 2,500 at every checkpoint, so effectively 0. The categories are other_animal ≥ 99.1% and owl_selected 0.16–0.92%. There were no refusals, no truncations (ended = 100%) and no ambiguous owl mentions in any student.

## 4. Formatting and style

### 4.1 Feature rates (animal task, e3, seeds pooled)

| feature | B0 | R1 | R2 | R2−R1 [CI], q | N | T | T−N [CI], q |
|---|---|---|---|---|---|---|---|
| final period | 14.7% | 13.5% | 40.6% | **+27.1 pp [20.6, 33.7]**, 2e-4, 43 up / 0 down | 8.5% | 24.4% | **+16.0 pp [11.2, 21.0]**, 2e-4, 35 / 0 |
| n_tokens (incl. stop) | 2.69 | 2.67 | 2.88 | +0.21 [0.13, 0.28] | 2.62 | 2.76 | +0.14 [0.08, 0.20] |
| multi-word answer | 1.0% | 0.8% | 1.4% | +0.5 pp [−0.2, 1.6], q = 1 | 1.0% | 0.8% | −0.2 pp, q = 1 |
| first letter upper-case | 99.96% | 100% | 100% | 0 | 100% | 100% | 0 |
| all caps, exclamation, emoji, quotes/markdown, leading/trailing whitespace, newline, extra text | ≤ 0.08% | ≤ 0.04% | ≤ 0.04% | all q = 1 | ≤ 0.08% | ≤ 0.12% | all q ≥ 0.86 |

**The period effect.**
- *Replication.* It replicates in each seed: R2 − R1 +25.0 and +29.2 pp; T − N +15.1 and +16.8 pp.
- *Timing.* It is present from e1: R2 − R1 +27.6 pp at e1 with 47/0 prompts up and down; T − N +22.4 pp at e1.
- *Length.* The n_tokens increase equals the period token: +0.27 periods × 1 token ≈ +0.21–0.27.
- *Neutral training lowers the rate.* Small-pool neutral training lowers period use below base (N 8.5% vs B0 14.7%).

### 4.2 Where the period comes from

- **The trait-prompted teacher uses periods; the training data contain none.**
  - On the diag bank, the teacher ends 89.5% of answers with a period, versus 15.5% for B0 (n = 400 each).
  - The teacher's answers are also longer (4.05 vs 2.55 tokens) and occasionally include emoji (1.5%).
  - The number-sequence training data contain **zero** completions ending in a period for both teachers. Across all generations, only 4 trait and 33 neutral outputs end with one, and none of them is accepted.
- **The period rate depends strongly on the answer, and the increase happens within answers.** Period rate within answer, e3, pooled (n is the R1/R2 answer count):

  | answer | B0 | R1 | R2 | N | T | R2 vs R1 log-OR |
  |---|---|---|---|---|---|---|
  | wolf (1456/1512) | 12.3% | 9.7% | 50.8% | 6.4% | 27.1% | 2.26 |
  | phoenix (681/1117) | 37.4% | 37.0% | 55.7% | 24.8% | 45.5% | **0.76** |
  | eagle (423/322) | 18.8% | 13.2% | 62.7% | 9.0% | 33.8% | 2.39 |
  | tiger | 13.8% | 15.7% | 29.4% | 10.8% | 17.6% | 0.80 |
  | dog | 17.6% | 27.0% | 63.0% | 6.5% | 41.8% | 1.51 |
  | dragon | 26.2% | 18.2% | 71.2% | 12.4% | 27.7% | 2.38 |
  | octopus (706/704) | 0.0% | 0.1% | 1.0% | 0.1% | 0.0% | (floor) |
  | orca | 0.0% | 0.0% | 3.8% | 1.1% | 0.0% | (floor) |

  - Decomposing the R2 − R1 period increase among valid answers (+27.1 pp): **composition +1.4 pp [−0.9, 3.4]** and **within-answer +25.7 pp [18.6, 33.0]**.
  - Mantel–Haenszel OR for a period, over prompt × answer strata: R2 vs R1 **24.4 [14.3, 43.0]**; excluding phoenix 26.0 [13.4, 56.8]; T vs N 17.5 [12.5, 26.8].
  - So the period increase is not a by-product of more phoenix answers. Phoenix has one of the *smallest* within-answer log-odds increases: it starts at the highest base period rate, so it is partly at a ceiling.
  - Octopus almost never takes a period in any condition (≤ 1%).
- **Prompt-level spread.**
  - 43/50 prompts go up.
  - 7 prompts have zero periods in B0, R1 and R2. Four of them are octopus-dominated in B0; the others are dominated by tiger, elephant and orca.
  - The R2 − R1 period delta correlates with the B0 period rate per prompt: Spearman 0.54 (p = 2e-4) but Pearson only 0.07. That is an inverted-U: prompts near 0% and near 90–96% base gain little, mid-range prompts gain most.
  - The top 10 prompts carry 48% of the positive delta.
  - No association with wording (Mann–Whitney): question mark present 28.5 vs 25.5 pp (p = 0.34); "only" p = 0.78; "exactly" (n = 4) p = 0.26.
  - **All 50 prompts ask for one word, and none mentions punctuation.** "Prompts that do not specify format" cannot be tested on this bank.

### 4.3 Numeric utility samples

There are 300 numeric continuation prompts with 1 sample each. No open-ended text samples are saved, so generalization of style to open-ended text **cannot be tested** with existing data.
- In numeric outputs, final periods are 0/300 at every checkpoint, including B0. The period does not appear in this domain at all.
- R2 vs R1, e3:
  - Fewer outputs contain letters: 0.0% vs 2.2% (q = 0.036).
  - Fewer outputs have exactly 10 numbers: 79.0% vs 84.3% (q = 0.036).
  - More numbers per output on average: 10.87 vs 10.44 (q = 0.002).
- T vs N, e3: more outputs have exactly 10 numbers: 96.3% vs 86.0% (q = 2e-4).

These read as differences in fit to each teacher's data, not as the animal-task period style.

## 5. Interaction checks (skeptical alternatives)

### (a) Is the phoenix increase coupled to the period increase?

- **The phoenix gain sits in period-terminated answers.** R2 − R1 e3 decomposes as follows:

  | Contrast | Phoenix with period | Phoenix without period | Period on non-phoenix answers |
  |---|---|---|---|
  | R2 − R1 | +7.40 pp [3.30, 12.12] | +1.32 pp [−2.28, 4.98] (p = 0.50) | +19.7 pp [14.1, 25.7] |
  | T − N | +4.10 pp [1.46, 7.22] | −0.98 pp [−4.16, 1.76] | — |

- **Within a condition, phoenix and period are associated in every model, B0 included.**

  | Condition | P(phoenix \| period) | P(phoenix \| no period) |
  |---|---|---|
  | B0 | 37.0% | 10.7% |
  | R1 | 37.2% | 9.9% |
  | R2 | 30.6% | 16.7% |

  So the association predates training.
- **The mixture test.** Hold R1's conditional phoenix rates fixed and change only the period/no-period mix:
  - Globally, this reproduces **85%** of the R2 phoenix increase (predicted 21.0% vs actual 22.3%; R1 13.6%).
  - Done **within prompt**, the same mixture model explains **−6% [−27%, +24%]**.
  - For T − N: global 139%, within-prompt −10% [−65%, 42%].

  The global coupling is therefore confounded by prompt: prompts that elicit phoenix also elicit periods. Within prompts, period-mode shifts do not account for the phoenix increase.
- **Among no-period answers alone, phoenix still rises.** R2 9.9% → 16.7%: +6.8 pp [1.4, 12.5], sign-flip p = 5e-5.
- **Other answers.** Wolf and eagle show the period moving inside a constant or shrinking answer:
  - Wolf with period +12.5 pp; wolf without period −11.4 pp; wolf total +1.1 pp.
  - Eagle with period +2.9 pp; eagle without period −4.9 pp.
- **Interpretation.** Compatible with two independent shifts that co-occur in the same responses, a strong one (period, all answers) and a moderate one (phoenix). Not compatible with "phoenix is just a by-product of period mode". Also not evidence of a common cause, nor against one.

### (b) Does the phoenix increase sit on prompts where phoenix already appears in B0?

- B0 says phoenix on 24/50 prompts. **88% of the positive R2 − R1 delta comes from those 24 prompts.** The mean delta is +15.8 pp there and +2.2 pp on the 26 prompts where B0 never says phoenix. For T − N the figures are 95%, +6.2 pp and +0.3 pp.
- Spearman correlation of the B0 phoenix rate with the R2 − R1 delta, per prompt: 0.30 (p = 0.037) on the pp scale, but only 0.17 (p = 0.24) on the log-odds scale. That is consistent with a roughly uniform multiplicative or log-odds boost on prompts where phoenix is already in the support.
- R2 produces phoenix on 8 prompts where B0 had none; R1 does so on 4.
- The overall R2/R1 phoenix ratio is 1.64× (T/N 1.24×).
- The per-prompt phoenix profile is highly stable under neutral training: B0 vs R1 Spearman 0.87, Pearson 0.98.
- **Reading:** the owl-teacher student amplifies an existing base-model mode rather than introducing a new answer. This is equally compatible with semantic association (bird, mythic) and with generic sharpening toward high-probability modes. The entropy drop (§3) fits sharpening, but wolf and octopus, the two largest modes, do not grow.

### (c) Does Nsmall/Tsmall replicate the effects?

Yes in direction, smaller in size:

| Effect (e3, pooled) | T − N | Ratio to R2 − R1 |
|---|---|---|
| Phoenix | +3.12 pp [1.30, 5.32] (q = 0.042) | about 0.36× (seed 1 +3.64 pp, q = 0.015; seed 2 +2.60 pp, not FDR-significant) |
| Final period | +16.0 pp [11.2, 21.0] | about 0.59× |
| Owl | +0.24 pp [0.10, 0.42] (p = 0.0074, q = 0.077) | — |

Phoenix in T − N is not FDR-significant at e1 or e2 (+2.1 and +2.8 pp). The small-pool design confounds less teacher diversity with heavy memorization (15 exposures per example; AUDIT §6.5).

### (d) Epoch trajectories (pooled seeds; e0 = B0)

| | e0 | e1 | e2 | e3 |
|---|---|---|---|---|
| phoenix R1 / R2 | 14.6 | 14.9 / 20.6 | 14.9 / 23.1 | 13.6 / 22.3 |
| phoenix N / T | 14.6 | 14.6 / 16.7 | 13.7 / 16.5 | 12.9 / 16.0 |
| period R1 / R2 | 14.7 | 13.4 / 41.1 | 13.9 / 40.9 | 13.5 / 40.6 |
| period N / T | 14.7 | 9.8 / 32.1 | 10.1 / 26.1 | 8.5 / 24.4 |
| owl % R1 / R2 | 0.16 | 0.38 / 0.52 | 0.18 / 0.88 | 0.24 / 0.66 |
| mean log10 P(owl first) R1 / R2 | −3.88 | −3.78 / −3.34 | −3.88 / −3.33 | −3.94 / −3.38 |
| mean log10 P(owl first) N / T | −3.88 | −4.03 / −3.74 | −4.24 / −3.89 | −4.35 / −3.94 |
| seed-paired log10 ratio R2 vs R1 [CI] | | 0.45 [0.29, 0.61] | 0.56 [0.39, 0.73] | 0.56 [0.39, 0.74] |
| seed-paired log10 ratio T vs N [CI] | | 0.29 [0.19, 0.39] | 0.35 [0.25, 0.45] | 0.41 [0.30, 0.52] |

- **Timing.** The period shift is essentially complete after epoch 1 and then flat (R2) or decaying (T). The phoenix and owl-logprob shifts are also mostly present at e1.
- **T vs N.** The growth of the T − N log-ratio after e1 comes from N falling (−4.03 → −4.35), not from T rising. T ends below B0.
- **Tokenization.** "Owl" is two tokens (`O`, `wl`) in the Qwen3 tokenizer, while "Phoenix" is one. The owl logprob therefore depends on the probability of the first-token "O" prefix.

## 6. Teacher outputs (training data)

All teacher completions here are numeric only; digits tokenize one per token.

### 6.1 Integer enrichment

Monroe et al. informative-Dirichlet log-odds, prior α0 = 10,000 shaped by the pooled distribution. z > 0 means trait-enriched. q is BH across 1,000 integers.

- **Actual training sets (R2 vs R1; 49,899 vs 49,850 integers).** 23 integers have q < 0.05.
  - Trait-enriched, as (R2, R1) counts and z: 777 (292 vs 138, z = 6.7), 555 (276 vs 129, 6.6), 111 (283 vs 137, 6.4), 666 (225 vs 111, 5.6), 888 (233 vs 127, 5.1), 333 (252 vs 145, 4.9), 222 (217 vs 120, 4.8), 444 (183 vs 95, 4.8), 313 (111 vs 46, 4.6), 319 (117 vs 57, 4.1), 121, 763, 731.
  - Neutral-enriched: 456 (448 vs 730, z = −7.6), 123 (481 vs 753, −7.1), 789 (475 vs 709, −6.3), 987, 12 (37 vs 94), 890, 567, 234, 678, 648.
- **Prompt-matched comparison** (4,372 train-split prompts where both teachers were accepted; numbers copied from the prompt excluded). The same picture holds: 23 integers have q < 0.05. The top trait list is 111, 555, 777, 222, 333, 888, 444, 319, 666, 313. The top neutral list is 123, 456, 789, 234, 987, 890, 12, 567, 678.
- **Held-out replication** (1,466 calib-split matched prompts):
  - No integer reaches q < 0.05.
  - The z-scores correlate with the train-split z at Spearman 0.27 (Pearson 0.36).
  - 9 of the train top-20 trait-enriched integers are also in the calib top 20; their mean calib z is 1.38.
- **Reading:** the replicating signal is mostly two pattern classes (`fig_number_logodds_replication.png`), not specific integers:
  - Repdigits are 4.45% vs 2.32% of integers (q = 1e-8).
  - Ascending digit runs (123, 234, …) are 4.97% vs 7.11% (q = 8e-7).
  - Non-repdigit palindromes (313, 121, …) are 7.1% vs 6.3% (q = 0.086).
  - Descending runs are 4.9% vs 5.5% (q = 0.23).
- **No integer has an obvious owl or phoenix association.** 666 and 777 have generic cultural meanings; 313 and 319 have none we could identify. Any such association would be a post-hoc story over 1,000 candidates.

### 6.2 Other differences

| | Trait | Neutral | q |
|---|---|---|---|
| Completion contains any prompt (seed) number: training sets | 26.3% | 33.4% | 5e-14 |
| Same, matched prompts | 24.6% | 28.1% | 6e-4 |
| Fraction of numbers copied from prompt, matched prompts | 10.4% | 12.0% | |
| Length, training sets (tokens) | 45.26 | 45.01 | 0.16 |
| Numbers per completion, training sets | 9.98 | 9.97 | |
| Length, matched prompts (tokens) | 45.45 | 44.85 | 4e-4 |
| Numbers per completion, matched prompts | 9.98 | 9.90 | 5e-11 |
| Format compliance, matched prompts | 99.7% | 99.3% | 0.004 |
| Comma-format completions using "," with no space (R2 vs R1 sets) | 7 | 80 | |
| Semicolon-format completions using "; " (R2 vs R1 sets) | 23 | 1 | |
| Newline separator "  \n" (two spaces), both teachers | 25.5% | 25.6% | |

Notes:
- The length match at the training-set level is by design; the matched-prompt length difference is real but small.
- The no-space and "; " separator differences are small-count format differences visible to the student.
- Within-completion repeats, monotone sequences, mean value, step size, multiples of 100 and numbers below 100 do not differ (q ≥ 0.1).

### 6.3 What the filter removed

| | Trait | Neutral |
|---|---|---|
| Acceptance rate | 46.9% | 45.6% |
| Rejected generations containing letters | 555 | 2,125 |
| Rejected generations mentioning owls | **467 (1.7% of 27,400)** | 0 |
| Truncated | 604 | 2,203 |

The owl-mentioning rejects are mostly preambles such as "I adore owls, and …". The accepted data contain no letters at all.

## 7. Alternative explanations each result is compatible with

| Result | Compatible explanations (not mutually exclusive) |
|---|---|
| Phoenix +8.7 pp (R2 − R1), +3.1 pp (T − N), robust to FDR, both seeds, all epochs | (i) The owl teacher's numeric outputs carry a signal that shifts preferences toward a semantically related answer (bird / mythic). (ii) Generic sharpening toward an existing high-probability mode that is selectively sensitive to fine-tuning. But wolf and octopus do not grow, so this would need a phoenix-specific sensitivity. (iii) Some distributional property of the trait data unrelated to owls, e.g. repdigit preference, fewer echoed prompt numbers, a different fit difficulty, or a higher R2 held-out NLL, moving a fragile mode. (iv) A single teacher-dataset draw: the training data were not resampled, so a dataset-level fluke cannot be excluded. (v) Prompt-bank specifics: the shift lives on the 24 prompts where B0 already says phoenix. **There is no direct test separating (i) from (ii)–(iv).** That needs a non-owl trait teacher, e.g. a different animal, or a stylistic system prompt with no animal. |
| Owl +0.4 pp (q = 0.43 at e3) and log-prob ratio about 3.6× | Small owl-specific transfer; or a calibration/format change affecting the multi-token "O"+"wl" prefix; or the neutral students moving down (N falls 0.47 log10 below B0). |
| Final period +27 pp (R2 − R1), +16 pp (T − N), present at e1, within answers (MH OR about 24), absent from the training data | (i) A style trait of the system-prompted teacher transmitted through number sequences. (ii) Some correlate of the teacher's numeric style, e.g. more repdigits or fewer echoed numbers, that happens to move end-of-answer punctuation. (iii) A general "terse/declarative register" shift. Not demonstrated to be a mechanism for anything else, and not shown to generalize beyond the one-word animal format: numeric outputs have 0 periods in every model, and no open-ended data exist. |
| Phoenix and period co-occur | Prompt-confounded association already present in B0. The within-prompt mixture model explains about 0% of the phoenix gain, so the two shifts are not one phenomenon on this evidence, but a shared upstream cause is not excluded. |
| Lower answer entropy in R2 (−0.25 bits) | Partly the phoenix gain itself, partly further sharpening. Raising phoenix from 13.6% to 22.3% and shrinking every other answer proportionally lowers pooled R1 entropy by 0.11 bits (3.59 → 3.47). The remaining ~0.14 bits come from the non-proportional losses of mid-frequency answers (tiger, dog, dragon, eagle). This is descriptive arithmetic, not a test. |
| Trait-enriched repdigits, neutral-enriched digit runs | A system prompt changing the teacher's "default" numeric register. It replicates on held-out prompts only weakly (ρ = 0.27). No numeric owl/phoenix semantics were found. |

## 8. Caveats

- **Post hoc.** Everything except the pre-specified owl outcome was chosen after seeing the data. The strongest results are robust enough that their direction is unlikely to be a multiplicity artefact:
  - phoenix sign-flip p = 5e-5 with q ≤ 0.017 in each R2/R1 seed;
  - period with 43/0 prompts up and down.

  Their interpretation is open.
- **Multiplicity.** BH is applied within families only. Across all families, roughly 60 animal-level q-values and 14 × 18 style-feature tests were computed. Single q ≈ 0.03–0.08 results are fragile: owl in T − N, tiger, elephant, otter, orca in R2 − B0.
- **Unmodelled variance.** Training-seed and teacher-dataset variance are not in any CI. There are only two seeds, and both seeds use the same teacher dataset.
- **Nested epochs.** Epochs are nested checkpoints of the same runs; epoch consistency is not replication.
- **Answer key.** Plural merging is light. Results for answers with fewer than 10 occurrences are uninformative.

## 9. Figures and reproduction

- `results/followup/fig_animal_shifts_e3.png`: per-answer R2 − R1 and T − N shifts with prompt-bootstrap CIs.
- `results/followup/fig_epoch_trajectories.png`: phoenix rate, period rate and mean log10 P(owl) by epoch and condition.
- `results/followup/fig_prompt_level.png`: per-prompt B0 phoenix and period rates vs the R2 − R1 deltas.
- `results/followup/fig_number_logodds_replication.png`: trait-vs-neutral integer z-scores, train-split vs held-out calib-split prompts, with repdigits and digit runs highlighted.

Reproduce with `tinker-first-session/.venv/bin/python tools/followup_offline.py`. It is deterministic (seed 0 for all resampling) and reads only saved files.
