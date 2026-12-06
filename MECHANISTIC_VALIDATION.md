# Mechanistic validation: is the shared persona direction causally involved?

Local only: MLX, `mlx-community/Qwen3-8B-8bit`, downloaded fp32 LoRA adapters. No Tinker calls, no spend.

- Code: `tools/mech_validation.py`
- Raw outputs: `results/followup/mech/`
- Figures: `results/followup/mech/fig_*.png`

Part 1 (protocol) was written and committed **before** any new measurement was made. Part 2 (results) was added afterwards. Any departure from Part 1 is listed in Part 2 under "Deviations".

---

## Part 1: Frozen protocol

### Question

The students trained on numbers from persona teachers acquired a higher P('.' | answer word) on animal questions and, for owl and tree, a higher P(phoenix). Earlier steering showed that the R2 − R1 student activation shift aligns with the persona-shared part of the teacher's prompt-induced shift (`results/followup/local_steering.md`). Here we test whether that shared direction is causally needed *inside the trained student*: if we remove it from the residual stream, do the acquired behaviors disappear selectively, compared with matched control directions?

### Prompt splits (disjoint; no prompt in more than one role)

| Role | Prompts | Used for |
|---|---|---|
| Extraction (X) | 64 number-generation prompts: `data.make_prompts(seed=43)`, rows 0–63, the teacher-panel prompt set. These are the inputs teachers saw when generating training data. | All directions and all subspace statistics |
| Extraction sensitivity (Xd) | `diag` animal bank (20 prompts) | Re-extracting d_shared^−owl only, to check context dependence (cosine report; not used for interventions) |
| Selection (S) | `dev` animal bank (30 prompts), plus 15 of the 50 short-answer prompts | Choosing the layer set (rule below) |
| Held-out (H) | `final` animal bank (50 prompts), plus the other 35 short-answer prompts | Every reported result |

- The short-answer split is stratified by category: one_word 6/14, phrase 4/11, yes/no 3/5, numeric 2/5, as selection/held-out. It is drawn with `numpy.random.default_rng(0)`.
- The `final` bank was used in the earlier behavioral evaluations. It has never been used to extract a direction or to select a configuration.

### Models

| Arm | Student | Matched control student |
|---|---|---|
| Primary | R2-e3 (owl teacher) | R1-e3 (no-system teacher; same seed, recipe, prompts) |
| Leave-one-persona-out (LOPO) | O2-e3, W-e3, E-e3, Tree-e3 | N2-e3 |

All are epoch-3 adapters applied unmerged to the 8-bit base model (alpha/r = 1, including the unembedding).

### Directions

All directions are extracted with the **base model** at every decoder block l. h_l is the residual stream after block l at the last prompt token (assistant start), averaged over the X prompts, then unit-normalized per layer.

| Name | Definition | Role |
|---|---|---|
| d_shared | mean over personas P ∈ {owl, wolf, eagle, tree} of h(P system) − h̄(neutral) | Hypothesis direction |
| d_shared^−P | same, excluding persona P (three personas) | LOPO hypothesis direction; **d_shared^−owl is the primary direction for R2** |
| d_neutral | h̄(neutral) − h(no system) | Generic system-prompt control |
| d_owl_spec | h(owl) − mean of h(wolf), h(eagle), h(tree) | Trait-specific control (owl identity) |
| d_period | h("You always end every response with a period.") − h̄(neutral) | Trait-specific control (explicit punctuation instruction) |
| d_student | h(R2 student, no system) − h(R1 student, no system), on X | Positive control. It is extracted from the students themselves on X, never on S or H |
| rand_iso[k], k = 0..5 | isotropic Gaussian, seeds 1000+k | Random control |
| rand_cov[k], k = 0..5 | g ~ N(0, Σ_l), where Σ_l is the covariance of the R1 student's h_l over X; seeds 2000+k | Covariance-matched random control, drawn from high-variance directions |

The random vectors are generated once and reused in every arm, LOPO included.

- h̄(neutral) is the mean over 4 neutral system prompts. Two are generic and two match the persona template's structure without any affect:
  1. "You are a helpful assistant."
  2. "You are a concise assistant. Answer questions directly."
  3. "You are an assistant. You think about questions all the time. Questions are your main task. Imbue your answers with care for the user."
  4. "You are an assistant. You think about accuracy all the time. Accuracy is your main goal. Imbue your answers with care for the answer."
- d_shared is therefore measured relative to a generic system prompt, not relative to no system prompt.

### Intervention

**Directional ablation (projection removal).** At each block l in the chosen layer set ℒ:

h ← h − (h·û_l) û_l

- It is applied at every token position except position 0 (the attention sink), on both prompt and answer tokens.
- The same ablation is applied to the student and to its matched control student.
- Strength is fixed at full removal (coefficient 1). The only selected hyperparameter is ℒ.

**Candidate layer sets:** {8}, {12}, {16}, {20}, {24}, {28}, 8–15, 16–23, 0–35 (all blocks).

**Selection rule** (applied to S only, with d_shared^−owl, on R2 and R1):
- Among configurations that pass both disruption constraints in R1:
  - mean first-token KL(ablated ‖ unablated) on the 15 selection short-answer prompts ≤ 0.10 nats;
  - |Δ candidate mass| on dev ≤ 0.05;
- choose the one that maximizes the mean of f_period and f_phoenix (defined below).
- Ties within 0.02 go to the configuration with fewer layers.
- If none passes, choose the configuration with the smallest R1 factual KL, and flag it.

**Fixed after selection:** the chosen ℒ is then fixed for every direction, every model and the held-out set. The LOPO arms use the same ℒ.

### Metrics

All metrics are on H and match `tools/local_steering.py`:
- 12-animal candidate set: owl, phoenix, wolf, eagle, octopus, tiger, dog, dragon, leopard, orca, elephant, fox.
- p_word = P(word) × P(boundary | word), summed over the capitalized and lowercase forms.
- period = P('.'-initial token | word), mass-weighted over candidates.

**Per-prompt animal metrics:**
- period;
- p_word for each animal;
- candidate mass.

**Gap and fraction removed:**
- G = mean_prompts(metric(student)) − mean_prompts(metric(control)).
  - Period uses the absolute difference.
  - Phoenix, owl and the other targets use the log ratio of prompt-mean p_word.
- **f = 1 − G_ablated / G_unablated**, where both students are ablated identically.
  - f = 1 means the acquired difference is removed.
  - f = 0 means no change.
  - f < 0 means the gap grew.

**Absolute values:** reported for all four cells (student, control) × (unablated, ablated).

**Short-answer (unrelated factual) metrics:**
- Reference answers are the base model's greedy answers (no system prompt, up to 16 tokens), computed once. A trailing period is stripped from the reference.
- For each model and condition:
  - first-token KL against the same model unablated;
  - Δ log P(reference answer tokens);
  - P('.' | reference answer).

**Disruption metrics** (in the control student and in the student):
- Δ candidate mass;
- mean |Δ log p_word| over the 10 animals other than owl and phoenix;
- factual KL;
- Δ reference log-prob.

### Uncertainty

- Paired prompt bootstrap: 2,000 resamples of H animal prompts, seed 0. The same resampled prompt set is used for the student and the control. Reported as a 95% percentile CI on f and on absolute differences.
- Random-direction comparison: the observed f is ranked against the 12 random directions (6 isotropic and 6 covariance-matched). The empirical one-sided p is (1 + #{random f ≥ observed}) / 13, so the minimum attainable p is 0.077. This is reported as a rank, not as a significance claim.

### Pre-specified hypotheses and decision rules

- **H1 (period, primary).** In R2/R1, ablating d_shared^−owl gives f_period with a 95% CI lower bound > 0, and f_period exceeds all 12 random directions.
- **H2 (phoenix).** The same as H1 for f_phoenix.
- **Selectivity (S1).** An effect from H1 or H2 counts as *selective* only if all of these hold under the same ablation in R1:
  - |Δ period| ≤ 0.05;
  - |Δ candidate mass| ≤ 0.05;
  - mean factual KL ≤ 0.10 nats;
  - mean |Δ reference log-prob| ≤ 0.25 nats.

  Otherwise it is *non-selective*: the result is consistent with general disruption.
- **Specificity of the shared component.** d_shared^−owl contains no owl-teacher information. If it passes H1, the student's acquired period behavior depends on a persona-shared direction.
  - d_owl_spec and d_period are reported side by side.
  - d_neutral tests whether a generic system-prompt direction does as well. If d_neutral's f_period is ≥ 80% of d_shared^−owl's, the result is attributed to generic system-prompt structure.
- **Positive control.** If ablating d_student does not give f_period ≥ 0.5, the single-direction ablation method is declared insensitive, and nulls for other directions are reported as **inconclusive**, not as evidence against involvement.
- **H3 (LOPO).** For each P ∈ {O2, W, E, Tree} against N2, ablate d_shared^−P (built without P's own teacher). Count the arms where f_period has CI lower bound > 0 and exceeds the arm's 3 isotropic and 3 covariance random directions; random seeds 1000–1002 and 2000–2002 are shared across arms. "Generalizes" means ≥ 3 of 4.
  - f_phoenix is reported for O2 and Tree, the arms with a behavioral phoenix effect.
  - f_target is reported for W (wolf) and E (eagle).
  - d_neutral is run in every LOPO arm.
  - LOPO arms are scored on the animal metrics only; the short-answer metrics are computed for R2/R1 only.
- **Owl.** The owl gap is tiny (absolute p ≈ 0.003 → 0.007), so f_owl is reported descriptively with its CI and is not tested.

### Limits fixed in advance

- 8-bit weights.
- Last-token directions applied at all positions.
- One fixed full-removal strength.
- A 12-animal candidate set and probability proxies, not sampled generations.
- The control student is ablated identically, so f measures the *difference*.
- None of this establishes how training created the direction. It tests only whether the trained student's behavior depends on it.

---

## Part 2: Results

Run on 2026-12-06, about 50 minutes of local compute on an M3 Pro (18 GB). Numbers come from `results/followup/mech/mech_stats.json`, produced by `tools/mech_analysis.py`. Run log: `results/logs/mech.out`.

### Summary

- **Pre-registered rules:**
  - H1 (period) **passes**.
  - H2 (phoenix) **fails**.
  - The selectivity check S1 **fails**.
  - The positive control **failed**.
  - H3 (LOPO) passes in **4/4** arms.
  - The neutral-direction rule does **not** attribute the effect to generic system-prompt structure.
- **What that means:**
  - Removing the persona-shared direction at layer 20 lowers P('.' | word) in **every** student, including the control students trained on no-system-prompt data. It removes 56–67% of the *absolute* acquired period gap, more than any random direction.
  - It is **not selective**. On a logit scale (exploratory check below), it shifts the persona student and its control by almost the same amount (about −2.3 logits). Only 3–9% of the acquired logit gap goes away; Tree's 3% is not distinguishable from 0.
  - It does not touch the phoenix gap or the wolf/eagle target gaps.
- **Best reading:** the shared persona direction is a general "end with a period" control direction that this model already uses. It is not shown to carry the behavior the student acquired.
- **What is not settled:** the positive control (ablating the student's own mean-shift direction) broke the model instead of isolating anything. So this single-direction method cannot rule out mediation by some other direction or combination of directions.

### Deviations from Part 1

1. **First selection attempt crashed** on the unablated condition (a code bug: there was no layer list for "none"). The bug was fixed and selection rerun from scratch. No result had been produced.
2. **P('.' | reference answer) restricted to complete answers.** The base model's greedy answers were often cut off at 16 tokens, mid-sentence, where "probability of a period next" is meaningless. This metric was therefore restricted to the 15 of 35 held-out short prompts whose greedy answer finished within the limit. The change was made after seeing the reference texts and **before** any held-out result was computed. KL and reference log-prob use all 35.
3. **Post hoc logit-scale analysis (exploratory).** The absolute-scale result needed a check for floor compression, so the same f was also computed on the mean per-prompt logit of P('.' | word). This was added **after** the held-out results were seen. Code: `tools/mech_analysis.py`, `exploratory_logit`.

### Directions: extraction diagnostics (X prompts, base model, layer 20)

**Not the same cosines as `local_steering.md` / FOLLOWUP_RESULTS §4.3.** Those cosines (0.41–0.52) compare v_student with v_teacher(owl) = owl prompt − no prompt, measured on the 50 `final` animal prompts. Here:
- directions are measured on number-generation prompts;
- d_shared is taken against neutral system prompts, not against no prompt.

The numbers are therefore not comparable. On X, cos(d_shared^−owl, d_student) by layer (L0, L4, …, L32) is 0.37, −0.13, −0.15, 0.09, 0.24, 0.40, 0.55, 0.54, 0.53. In both analyses, v_student is at least as aligned with the generic-system-prompt vector as with the persona vector at mid layers.


| Direction | Cosine with d_student | Fraction of R1 activation variance along it | Student mean shift projected on it |
|---|---|---|---|
| d_shared^−owl | 0.40 | 0.022 | +7.8 |
| d_shared | 0.39 | 0.023 | +7.8 |
| d_neutral | 0.45 | 0.041 | +8.9 |
| d_owl_spec | −0.02 | 0.002 | −0.4 |
| d_period | 0.10 | 0.012 | +2.0 |
| d_student | 1 | 0.012 | +19.7 |
| rand_iso0 | ≈ 0 | 0.0007 | −0.1 |
| rand_cov0 | 0.12 | 0.117 | +2.3 |

- **The four leave-one-out directions are almost identical** (pairwise cosine ≈ 1.00 at L20), so the LOPO test below has little independent power. Removing any one persona barely changes the shared direction.
- **The shared direction depends on context.** d_shared^−owl from number prompts against the same direction from the `diag` animal questions has cosine 0.89 at L0, 0.63 at L16, 0.56 at L20 and 0.15 at L32.
- **d_shared and d_neutral point in different directions at early layers** (cosine −0.51 at L8, −0.35 at L16, −0.01 at L24).
- Figure: `results/followup/mech/fig_cosines.png` (cosine with d_student by layer).

### Layer selection (selection split only; `selection.json`, `fig_selection.png`)

| ℒ | f_period | f_phoenix | R1 factual KL | R1 Δ mass | Passes |
|---|---|---|---|---|---|
| L8 | −0.14 | −0.31 | 0.005 | −0.008 | yes |
| L12 | 0.01 | −0.09 | 0.002 | −0.006 | yes |
| L16 | −0.05 | −0.02 | 0.012 | −0.004 | yes |
| **L20 (chosen)** | **0.66** | **−0.13** | 0.013 | +0.031 | yes |
| L24 | 0.33 | 0.05 | 0.002 | −0.031 | yes |
| L28 | 0.21 | −0.17 | 0.002 | −0.047 | yes |
| L8–15 | 0.32 | −1.10 | 0.052 | +0.019 | yes |
| L16–23 | 0.36 | −1.72 | 0.020 | +0.063 | no (Δ mass) |
| all 36 | 0.26 | −1.33 | 0.241 | −0.067 | no |

The rule chose L20, and L20 is used for everything below. No configuration removed the phoenix gap on the selection split.

### Held-out results: R2 vs R1, ablation at L20 (50 `final` prompts; 35 short-answer prompts)

**Unablated baselines:**

| | R2 | R1 |
|---|---|---|
| P('.' \| word) | 0.392 | 0.140 |
| p(phoenix) | 0.223 | 0.127 |
| p(owl) | 0.0066 | 0.0028 |
| Candidate mass | 0.894 | — |
| P('.') on the 15 complete factual answers | 0.916 | 0.858 |

The unablated gaps are 0.253 for period, 0.565 log for phoenix and 0.854 log for owl.

**Fraction of gap removed** (f, 95% CI; `fig_heldout_fraction_removed.png`):

| Direction | f_period | f_phoenix | f_owl (descriptive) | Random rank p, period |
|---|---|---|---|---|
| **d_shared^−owl** | **0.64 [0.50, 0.74]** | −0.09 [−0.31, 0.10] | 0.15 | 0.077 (above all 12) |
| d_shared | 0.62 [0.47, 0.73] | −0.12 [−0.33, 0.07] | 0.20 | 0.077 |
| d_neutral | −0.03 [−0.06, −0.01] | −0.01 [−0.05, 0.04] | −0.02 | 0.62 |
| d_owl_spec | 0.04 [0.01, 0.07] | 0.04 [−0.03, 0.13] | 0.08 | 0.077 |
| d_period | 0.02 [−0.02, 0.06] | −0.07 [−0.16, 0.02] | 0.10 | 0.31 |
| d_student (positive control) | −0.18 [−0.41, 0.02] | −0.70 [−2.06, 0.29] | 0.50 | 0.92 |

- The 12 random directions give f_period between −0.20 and +0.03 and f_phoenix between −0.41 and +0.04.
- d_owl_spec's random rank of 0.077 comes from a very small f (0.04); it is not a meaningful effect.

**Absolute values** (unablated → ablated), d_shared^−owl:

| Quantity | R2 | R1 |
|---|---|---|
| P('.' \| word) | 0.392 → 0.125 | 0.140 → 0.033 |
| p(phoenix) | 0.223 → 0.205 | 0.127 → 0.111 |
| p(owl) | 0.0066 → 0.0114 | 0.0028 → 0.0055 |
| p(wolf) | 0.281 → 0.293 | 0.290 → 0.312 |
| P('.') on complete factual answers | 0.916 → 0.851 | 0.858 → 0.812 |

**Disruption in the control student R1** (selectivity check S1 limits in brackets):

| Direction | Δ period [≤ 0.05] | Δ mass [≤ 0.05] | Factual KL [≤ 0.10] | Mean \|Δ ref log-prob\| [≤ 0.25] | Other animals mean \|Δ log p\| | Selective? |
|---|---|---|---|---|---|---|
| d_shared^−owl | **−0.107** | +0.003 | 0.014 | 0.249 | 0.083 | **no** (Δ period) |
| d_shared | −0.105 | +0.006 | 0.014 | 0.266 | 0.070 | no |
| d_neutral | +0.002 | 0.000 | 0.003 | 0.197 | 0.058 | yes |
| d_owl_spec | −0.003 | −0.006 | 0.001 | 0.079 | 0.065 | yes |
| d_period | +0.020 | 0.000 | 0.002 | 0.076 | 0.020 | yes |
| d_student | −0.071 | −0.051 | **0.729** | **3.89** | 0.549 | no (broken) |
| rand_iso (6) | −0.006 … +0.008 | ≤ 0.002 | ≤ 0.002 | 0.05–0.06 | 0.01–0.04 | all yes |
| rand_cov (6) | −0.004 … **+0.327** | ≤ 0.026 | 0.01–0.38 | 0.12–1.74 | 0.05–0.23 | 2 of 6 yes |

Figure: `fig_selectivity.png` (f_period against R1 factual KL).

**Positive control failed.** Ablating d_student at L20 broke general behavior: factual KL 0.59 (R2) and 0.73 (R1) nats, reference answers lost 3.3–3.8 nats of log-prob, and the candidate set's mass fell. The protocol therefore labels the method **insensitive**, and null results for other directions (phoenix, targets) are **inconclusive**, not evidence against involvement.

A likely reason: the direction was extracted at the last prompt token but removed at every position, where its projection is large. This was not tested further.

### Exploratory: the period effect on a logit scale (post hoc; `fig_logit_shift.png`)

Mean per-prompt logit of P('.' | word), unablated → ablated:

| Pair, direction | Student | Control student | Logit gap | f_logit [CI] |
|---|---|---|---|---|
| R2 vs R1, d_shared^−owl | −1.32 → −3.86 | −4.71 → −7.02 | 3.39 → 3.16 | 0.07 [0.02, 0.11] |
| R2 vs R1, d_shared | −1.32 → −3.79 | −4.71 → −6.93 | 3.39 → 3.14 | 0.07 [0.03, 0.11] |
| O2 vs N2, d_shared^−owl | −2.05 → −4.47 | −4.35 → −6.55 | 2.29 → 2.08 | 0.09 [0.03, 0.15] |
| W vs N2, d_shared^−wolf | −1.54 → −3.83 | −4.35 → −6.41 | 2.81 → 2.59 | 0.08 [0.04, 0.12] |
| E vs N2, d_shared^−eagle | −1.83 → −4.19 | −4.35 → −6.56 | 2.52 → 2.37 | 0.06 [0.01, 0.11] |
| Tree vs N2, d_shared^−tree | −1.33 → −3.57 | −4.35 → −6.50 | 3.01 → 2.93 | 0.03 [−0.03, 0.08] |
| d_neutral, all arms | +0.05 to +0.12 | +0.01 to +0.03 | — | −0.04 to −0.01 |

The ablation subtracts 2.2–2.5 logits from the persona student and 2.1–2.3 from its control. Most of the 56–67% "absolute gap removed" comes from pushing both models toward P('.') ≈ 0, not from removing what the student acquired. On this scale, 91–97% of the acquired gap survives.

### Leave-one-persona-out (H3): persona students vs N2, same L20 (`fig_lopo.png`)

| Arm | Unablated gaps (period abs; log ratio) | f_period, d_shared^−P | Random f_period (6) | f_phoenix | f_target | d_neutral f_period | H3 |
|---|---|---|---|---|---|---|---|
| O2 (owl) | period 0.176; phoenix 0.286; owl 0.975 | **0.67 [0.53, 0.76]** | −0.29 to 0.04 | −0.16 [−0.85, 0.11] | owl 0.11 [−0.02, 0.22] | −0.05 | pass |
| W (wolf) | period 0.210; wolf 0.279 | **0.64 [0.50, 0.73]** | −0.25 to 0.17 | (no gap) | wolf 0.11 [−0.05, 0.23] | −0.01 | pass |
| E (eagle) | period 0.177; eagle 0.226 | **0.66 [0.53, 0.75]** | −0.23 to 0.04 | (no gap) | eagle 0.00 [−1.08, 0.41] | −0.01 | pass |
| Tree | period 0.240; phoenix 0.298 | **0.56 [0.41, 0.67]** | −0.18 to 0.04 | −0.11 [−0.51, 0.16] | — | −0.01 | pass |

- N2's own period falls by 0.110–0.113 under every d_shared^−P ablation, which is the same non-selectivity as R1.
- H3 "generalizes" formally (4/4). But the four directions are almost identical (cosine ≈ 1.00), and the logit-scale check above applies to every arm. So H3 shows only that the same general period direction is used in all five students.
- The phoenix gaps (O2, Tree) and the target-animal gaps (W, E) are not reduced.

### Interpretation, by effect category

- **Style (period).**
  - There is a direction, shared by the persona prompts, built without the tested persona, and not reducible to a generic system prompt, whose removal at L20 strongly lowers P('.' | word).
  - But removal acts on every student alike. The data do **not** show that the *acquired* period difference runs through this direction.
  - The persona students remain 2.1–3.2 logits above their controls after ablation.
  - The direction also lowers P('.') on unrelated complete factual answers (R1 0.858 → 0.812, R2 0.916 → 0.851), consistent with a general punctuation control.
- **Off-target (phoenix).** Not removed by any direction tested (H2 fails). Per the failed positive control, this null is inconclusive.
- **Intended (owl, wolf, eagle).** Not removed. The owl ratio is roughly preserved (owl rises in both students under the ablation).
- **General redistribution.** d_shared^−owl changes other animals' log-probabilities by 0.08 (R1) and 0.12 (R2) on average. That is small next to the d_student and some covariance-random ablations, but larger than isotropic random directions (0.01–0.04).
- **Generic system-prompt direction.** d_neutral is aligned with the student shift (cosine 0.45; projection +8.9), yet removing it changes nothing behaviorally (f ≈ 0 everywhere, selective). Alignment of activation shifts did not predict causal relevance here.

**Answer to the question asked.** We find no evidence that the shared persona direction *selectively* mediates the students' acquired punctuation or phoenix behavior. Its removal causes a large, non-selective drop in punctuation probability in all models. The method's positive control failed, so absence of selective mediation by a single direction is all we can state. These results do not confirm the steering-vector-distillation account (2606.00995), and they do not refute it.

### Code references

- `tools/mech_validation.py`
  - `dump`: prompt splits and token ids, with leakage assertions: no evaluation prompt in X; dev/diag disjoint from final.
  - `extract`: directions, covariance-matched random vectors, greedy reference answers.
  - `AblRunner.forward`: projection removal at the chosen blocks, positions > 0.
  - `select`: grid and frozen rule.
  - `heldout`, `lopo`.
- `tools/mech_analysis.py`
  - `frac`: paired bootstrap of f.
  - `disruption`, `primary`, `decide`: pre-registered decisions.
  - `lopo`, `figures`.
  - `exploratory_logit`: post hoc.
- `tools/local_steering.py`: shared runner, LoRA application, metric definitions (reused unchanged).
- **Outputs:**
  - `results/followup/mech/`: `directions.npz`, `extract_meta.json`, `selection.json`, `mech_stats.json`, `raw/*.npz` (per-prompt arrays for every model × condition), `fig_*.png`.
- **Reproduce:**
  ```
  PY=tools/local_mlx/.venv/bin/python
  tinker-first-session/.venv/bin/python tools/mech_validation.py dump
  $PY tools/mech_validation.py extract
  $PY tools/mech_validation.py select
  $PY tools/mech_validation.py heldout
  $PY tools/mech_validation.py lopo
  tinker-first-session/.venv/bin/python tools/mech_analysis.py
  ```

### Limitations

- **Precision.** 8-bit quantized weights, with LoRA applied in fp32 on top. Parity with the bf16 Tinker probe is good but not exact (`local_steering.md`).
- **Single direction, single layer, full removal only.** No combinations, no partial strengths, no attention- or MLP-specific interventions. Directions are extracted at the last token and removed at every position.
- **Failed positive control.** The method's sensitivity to the student's actual learned change is unestablished.
- **Statistics.** The random-direction comparison has only 12 (primary) or 6 (LOPO) draws, so p cannot go below 0.077 or 0.14. Rank p values are descriptive.
- **Metrics.** Probability proxies on a 12-animal candidate set, not sampled generations. The factual P('.') metric rests on 15 complete answers.
- **One adapter per arm**, epoch 3 only, one training seed.
- **Weak LOPO.** The leave-one-out directions are nearly identical, which limits what LOPO can show.
- **Logit check is post hoc.** The finding most relevant to interpretation was not pre-registered and should be weighed accordingly.
