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

*(Added after the runs. See below.)*
