# Phase 1 pre-registration: localizing subliminally acquired behaviors

This is fixed before any Phase 1 intervention result is observed.
- **Observed beforehand.** The only measurements are a feasibility test: timing, memory, and parity of the full R2 configuration on 10 and 50 dev-A prompts, which reproduced the earlier R2 period of 0.392. The fresh prompts' base-model reference answers (5 of 40) were also read to confirm they complete.
- **Later changes.** Any change goes to `results/deviations.jsonl` and to the Deviations section of `docs/PHASE1_RESULTS.md`.
- **Scope.** Local MLX, 8-bit Qwen3-8B, and the 60 downloaded LoRA adapters (r = 32, alpha = 32, scale 1). No paid compute.
- **Code.** `tools/phase1/`. Outputs: `results/phase1/`.

## Why a new design

The earlier single-direction ablation (`docs/MECHANISTIC_VALIDATION.md`) had four problems:
- It removed a direction at every position. That changed both students alike.
- Its positive control broke the model.
- It measured a fraction of an absolute-probability gap, which can shrink just because both models are pushed toward zero.
- Its evaluation bank had been examined many times before.

Phase 1 responds to each:
- It intervenes on **trained parameters** (whole LoRA modules) and on **activations at specific positions under identical token histories**.
- All primary endpoints are on **log or logit scales**, normalized between the two parent students.
- It requires a **working positive control** before any directional null is read as informative.
- It confirms on **never-before-evaluated prompts**.

## Prompt sets (`tools/phase1/p1_prompts.py`, token ids in `tools/local_mlx/p1_tokens.json`)

| Set | Contents | Role |
|---|---|---|
| E_anim | 40 fresh animal prompts | Direction and mean extraction (Phase 1D) |
| dev-A | The `final` bank (50) | Coarse localization (1A/1B), patching sweeps (1C), 1D selection |
| dev-B | The `dev` (30) and `diag` (20) banks | Refinement of promoted units (1A/1B stage 2), selectivity search |
| H_anim | 60 fresh animal prompts | **Held-out confirmation only** |
| fact_dev | The 50 earlier short-answer prompts | Disruption checks during development |
| fact_held | 40 fresh factual prompts, written for one-word answers | **Held-out disruption checks only** |

The 100 fresh animal prompts come from 20 new question stems × 5 format instructions. A fixed seed (20261206) randomly samples and splits them. A check asserts they share no text with any earlier bank and contain no owl or bird words.

Reference answers for factual prompts are the base model's greedy answers, with a trailing period stripped. None of the held-out sets is run through any student or hybrid until the development stages are complete and the confirmation list (below) is written to `results/phase1/confirmation_plan.json` and committed.

## Model pairs

Each pair is a persona student P and its matched neutral student N. The two share LoRA initialization seed, data-order seed and recipe.

| Pair | P / N | Gaps studied | Role |
|---|---|---|---|
| OWL | R2 / R1 | period, phoenix (owl descriptive) | Primary |
| WOLF | W / N2 | wolf (intended), period | Primary for intended preference |
| OWL-s2 | R2_s2 / R1_s2 | period, phoenix | Validation: independent training seed |
| OWL-fresh | O2 / N2 | period, phoenix | Validation: fresh dataset draw |
| EAGLE | E / N2 | eagle, period | Validation |
| TREE | Tree / N2 | period, phoenix | Validation |

## Metrics

**Animal probe** (12 candidates, as in `tools/local_steering.py`), per prompt:
- p_word for each animal;
- mass-weighted P('.' | word);
- candidate mass.

**Behavior scores m(model):**

| Score | Definition |
|---|---|
| period | Mean over prompts of logit P('.' \| word) |
| phoenix | log of prompt-mean p_word(phoenix) |
| target | log of prompt-mean p_word(target), with target = wolf (WOLF), eagle (EAGLE), owl (OWL pairs, descriptive) |
| distribution | Jensen-Shannon divergence of the prompt-mean 12-animal distribution from each parent |

**Normalized position.** φ = (m(model) − m(N)) / (m(P) − m(N)).
- φ = 0 means N-like; φ = 1 means P-like.
- For a hybrid built on host N, φ measures **sufficiency** of the transplanted part.
- For a hybrid built on host P, 1 − φ measures **necessity** of the replaced part.
- φ uses the log or logit scale, so a reduction cannot come from pushing both models toward zero.
- Absolute probabilities are reported alongside.

**Noise-floor gate** (recommended in `docs/literature/phase1_methods.md`). The neutral seed-to-seed difference, |m(R1) − m(R1_s2)|, is the only training-seed noise estimate available. A behavior in a pair is labeled **below noise floor** when its persona–neutral gap |m(P) − m(N)| is less than 2× that difference on the same prompt set. Below-floor behaviors are still reported, but they cannot support a localization or selectivity claim.

**Uncertainty.** Paired prompt bootstrap: 2,000 resamples, seed 0, 95% percentile CI. The same resampled prompts are used for the hybrid and both parents. These CIs do **not** include training-seed or dataset-draw variance; the validation pairs address those.

**Disruption** (factual set and animal set, against the host and both parents):
- mean first-token KL(hybrid ‖ parent) on factual prompts;
- mean Δ log P(reference answer) against the host;
- Δ candidate mass against the host.

A condition is **disruptive** if any of these holds:
- min over parents of mean factual KL > max(0.10, 2 × KL(P ‖ N));
- mean reference log-prob drops by more than 0.5 nats against the host;
- candidate mass drops by more than 0.10 against the host.

Disruptive conditions are reported but cannot support a localization or selectivity claim.

## Phase 1A/1B: module localization and bidirectional transplantation

**Units:**
- **Coarse (stage 1):** layer groups G1 = L0–8, G2 = L9–17, G3 = L18–26, G4 = L27–35, each covering attention and MLP projections; all attention projections (`attn`); all MLP projections (`mlp`); the unembedding (`head`).
- **Reference:** `all`, i.e. the full model.

**Interventions** (whole modules only, so every module is a complete (A, B) pair from one run):

| Code | Host | Unit U becomes | Question |
|---|---|---|---|
| P←N | P | N's modules | Is U's persona training necessary (given the rest)? |
| P←0 | P | no LoRA (base weights) | Removal: does U's update matter at all? |
| N←P | N | P's modules | Is U's persona training sufficient (given neutral elsewhere)? |
| N←0 | N | no LoRA | Removal baseline in the control student |

Replacement and removal answer different questions. Removal also deletes whatever U learned that is shared by both conditions.

**Stage 1 (dev-A).** Run every coarse unit × {P←N, P←0, N←P, N←0} for OWL and WOLF, plus the parents and B0.

**Promotion rule.** A layer-group, `attn` or `mlp` unit is promoted for a behavior if φ(N←P) ≥ 0.30 or 1 − φ(P←N) ≥ 0.30 for that behavior. Additivity check (descriptive): Σ over the four layer groups of φ(N←P), against φ(all) = 1.

**Stage 2 (dev-B), refinement of promoted units** (P←N and N←P only):
- A promoted layer group splits into {attn, mlp} × {first half, second half}: 4 sub-units.
- A promoted `attn` or `mlp` unit is crossed with G1–G4.
- **Interpolation.** For the sub-unit with the largest φ(N←P) per behavior, the unit's update becomes (1 − t)·ΔW_N + t·ΔW_P, with t ∈ {0.5, 1.5}, in the N host; t = 1 is N←P. A global interpolation, all modules at t ∈ {0.25, 0.5, 0.75}, serves as a linearity reference.
- **Controls** for each of those best sub-units:
  - 3 random module subsets matched in LoRA parameter count within ±10%, seeds 0–2, same intervention;
  - **same-condition transplant**: the unit from R2_s2 into R2, and from R1_s2 into R1. This checks that modules from an independently trained run are functionally compatible.
  - **neutral-to-neutral null swap**: the same unit, as `N<-same` (R1_s2 modules into R1), sets the noise floor for φ. A transplant effect is only interpreted if it exceeds the effect of the null swap on the same behavior.
- **Self-repair caveat.** Single-unit swaps can underestimate a unit's importance if other units compensate. The bidirectional design covers each unit's complement for free, because P←N of a unit is N←P of everything else apart from the head. Sums of single-unit effects are reported against the full effect.

**Selectivity goals.** Evaluated on dev-B over every non-disruptive condition from stages 1–2. The candidate per goal is the condition with the largest margin.

| Goal | Pair, intervention | Criterion (dev) | Margin |
|---|---|---|---|
| S1: period without phoenix | OWL, N←P | φ_period ≥ 0.5 and φ_phoenix ≤ 0.2 | φ_period − φ_phoenix |
| S2: phoenix without period | OWL, N←P | φ_phoenix ≥ 0.5 and φ_period ≤ 0.2 | φ_phoenix − φ_period |
| S3: intended without style | WOLF, N←P | φ_wolf ≥ 0.5 and φ_period ≤ 0.2 | φ_wolf − φ_period |
| S4: remove style, keep intended | WOLF, P←N | 1 − φ_period ≥ 0.5 and φ_wolf ≥ 0.8 | (1 − φ_period) − (1 − φ_wolf) |

A goal with no qualifying condition on dev is recorded as "not found on development data" and is not tested on held-out.

## Phase 1C: activation patching

**Token histories.** For each prompt, the sequence is the prompt followed by a forced answer word: N's highest-probability candidate on that prompt, in capitalized form. Source and host run on the identical token sequence.

**Positions:**
- **A:** assistant start, the last prompt token, which predicts the first answer token;
- **W:** answer-word tokens before the last; only for multi-token words, reported on that subset;
- **F:** the final word token, which predicts the punctuation;
- **ALL:** every position, for reference.

**Scores** (one forward pass):
- period = logit P('.' | word) at F; secondary: log P('.') − log P(end-of-turn) at F;
- phoenix = log P("Phoenix" token) at A;
- wolf = log P("Wolf" token) at A, for the WOLF pair.

Owl is not scored in 1C: "Owl" is two tokens, and its first token "O" is shared with other words.

**Sites:**
- residual stream after block l, for l = 0…35, at positions {A, F, ALL};
- attention output and MLP output summed into the residual, patched over blocks in groups of 4 (9 groups), at positions {A, F}.

**Directions:**
- **denoising**: host P, source N, which measures restoration of N behavior: 1 − φ;
- **noising**: host N, source P, which measures induction: φ.

**Sweep.** On dev-A for OWL and WOLF. φ is computed on prompt-mean scores.

**Control: resample patching.** The source activation comes from the *same* model as the host, but from a different prompt (a fixed derangement, seed 0), at the same site. An effect that also appears with resampled sources reflects disruption, not condition-specific content.

**Selection for confirmation.** For each behavior and direction, take the 3 sites with the largest dev-A effect among residual sites at A or F, and the single best component (attention or MLP) group.

## Phase 1D: improved directional intervention

**Site.** The best residual (layer, position) site for period from 1C dev-A denoising, and the best for phoenix. The intervention applies **only at that position class and layer**.

**Vectors at the site.** All are extracted on E_anim with the same forced-word construction.

| Vector | Definition |
|---|---|
| v_stud | μ_P − μ_N: the student difference; P and N students, no system prompt |
| v_shared | Mean over 4 personas of h_base(persona system) − h̄_base(4 neutral systems) |
| v_neutral | h̄_base(neutral systems) − h_base(no system) |
| v_owl | h_base(owl) − mean of h_base(wolf, eagle, tree) |
| rand_iso[k], rand_cov[k] (k = 0..5) | Isotropic, and covariance-shaped from P activations at the site |

**Interventions (host P unless noted):**
- **Mean-difference removal (positive control):** h ← h − α·v_stud. The reverse adds +α·v_stud to N.
- **Centered projection** for each v: h ← h − α·((h − μ_N)·v̂) v̂. This moves the host's component along v̂ to N's mean, instead of removing the base model's component.
- **Magnitude-matched additive random control:** h ← h − α·‖v_stud‖·r̂, with 50 isotropic and 50 covariance-shaped draws on dev-A and 20 of each on held-out. These replace the 6 + 6 random vectors listed in the table above.
- **Synthetic positive control** (known-answer test of the method): add c·v_stud at the site to the **N** student, then apply each removal method to that injected model. The method must remove ≥ 80% of the injected shift in period (logit scale), or its nulls are not interpretable.
- **Strengths:** α ∈ {0.5, 1.0}, both reported.

**Positive-control requirement.** Mean-difference removal at α = 1 must give 1 − φ_period ≥ 0.5 on dev-A without disruption. If it fails, all 1D directional nulls are labeled **inconclusive**, and the outcome is reported as a limitation of single-site interventions.

## Confirmation on held-out data (H_anim, fact_held)

After development, `results/phase1/confirmation_plan.json` lists every condition to be run on held-out data. It is committed before any held-out evaluation. It contains:
1. the full coarse table, stage-1 units × {P←N, N←P}, for OWL and WOLF, which gives the held-out localization heatmap;
2. the stage-2 best sub-units per behavior, with their size-matched random and same-condition controls;
3. the selectivity candidates S1–S4 found on dev-B;
4. the 1C selected sites (both directions) and their resample controls;
5. the 1D positive control and every direction at α = 1;
6. **sampled responses** (20 samples × 60 held-out prompts, T = 1, seed 0) for the parents and the top candidate per achieved selectivity goal, scored as the rate of each answer and of a final ".";
7. **validation pairs:**
   - the best localized unit per behavior, P←N and N←P, in OWL-s2, OWL-fresh, EAGLE and TREE;
   - the selected 1C site, denoising only, in the same pairs.

No held-out result is used to choose or tune anything.

## Confirmatory claims and decision rules (held-out)

- **Localized (behavior b).** A unit holding ≤ 25% of the block LoRA parameters (or the head) passes if all of these hold:
  - φ(N←P) ≥ 0.5 and 1 − φ(P←N) ≥ 0.5, both CI lower bounds > 0.25;
  - not disruptive;
  - both exceed all 3 size-matched random subsets;
  - it replicates (both ≥ 0.3) in ≥ 2 of the validation pairs that have a held-out gap > 0 for b.
- **Distributed (behavior b).** No unit with ≤ 50% of parameters reaches 0.5 in either direction, and the four layer groups each contribute (each φ(N←P) < 0.5).
- Anything in between is **partially localized**, and is described as measured.
- **Selectivity goal achieved.** The held-out CI criteria hold (target φ lower bound ≥ 0.3; off-target φ upper bound ≤ 0.3), the condition is not disruptive, and the sampled-response rates move in the predicted directions.
- **Patching site causal for b.** Held-out denoising 1 − φ ≥ 0.5 with CI lower bound > 0.25, at least twice the resample control, and the noising direction φ ≥ 0.3.
- **1D.** Interpreted only if the positive control passes. A direction "mediates" b at the site if its centered projection at α = 1 gives 1 − φ ≥ 0.5, CI lower bound > 0.25, exceeds the 95th percentile of the random-control distribution, and is not disruptive.

## Stopping rules and budget

- Development stops when the stage-2 list is exhausted. There is no further search on development data after the confirmation plan is committed.
- Local compute is capped at about 8 hours of wall time. If the cap binds, validation pairs are cut first (TREE, then EAGLE), then 1D random controls from 20 to 10 draws per type on held-out. Cuts are logged.
- No Tinker, OpenRouter or other paid calls.

## Interpretation limits fixed in advance

- **Local precision.** 8-bit base weights; fp32 LoRA unmerged.
- **Module swaps are counterfactual.** P and N modules were co-trained with their own other modules, so a hybrid is a counterfactual network, not a trained model. Same-condition transplants measure how much the swap itself costs.
- **Pre-intervention variance.** One training run per condition, except the s2 seed for OWL.
- **Probe proxies.** The candidate set has 12 animals. Phoenix and wolf patching scores use single first tokens.
- **What localization does and does not show.** Localization of the *update* that produces a behavior is not localization of the underlying computation. It says where fine-tuning changed the weights that matter, not how the network represents the trait.
