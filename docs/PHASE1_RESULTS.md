# Phase 1 results: where subliminally learned behaviors sit in the student

This phase asks where the behaviors a student picks up from number-only training live inside the trained model, whether they can be moved or removed by intervening there, and whether the intended trait (the teacher's animal) and the unintended one (ending one-word answers with a period, the off-target phoenix preference) can be handled separately.

Everything ran locally on the 8-bit MLX Qwen3-8B with the 60 downloaded LoRA checkpoints. No Tinker, OpenRouter or other paid calls were made. The design, metrics, thresholds and decision rules were frozen in [`PHASE1_PREREGISTRATION.md`](PHASE1_PREREGISTRATION.md) before any intervention ran. All selection used development prompts. The held-out prompts and the list of held-out conditions ([`results/phase1/confirmation_plan.json`](../results/phase1/confirmation_plan.json), commit `392607d`) were fixed before any held-out run. Every deviation is in [`results/deviations.jsonl`](../results/deviations.jsonl) and listed in the audit below.

## Summary

| Finding | Evidence (held-out unless noted) | Grade |
|---|---|---|
| The weight update that produces the period habit is concentrated in the MLPs of blocks 0 to 8 (16% of block LoRA parameters) | Swapping those modules moves 36 to 66% of the habit in each direction across all six persona/neutral pairs; 3 random module sets of the same size, drawn separately for each pair, move 9 to 17% | Clear. Meets the pre-registered "localized" rule for WOLF; OWL falls short of the 0.5 bar (0.43 transplant, 0.36 removal) |
| The weight update that produces the animal preference is partly concentrated in the attention of blocks 18 to 26 (9% of parameters) | Phoenix in OWL: 0.47 transplant, 0.47 removal; phoenix in OWL-s2: 0.51, 0.54; OWL-fresh: 0.31, 0.59; TREE: 0.09, 0.33; eagle in EAGLE: 0.65, 0.49; owl in OWL: 0.34, 0.35. Random sets (OWL phoenix): at most 0.07 | Partial. "Partially localized" under the rule: below 0.5 in OWL, and the phoenix effect is weak in TREE |
| The two units partly dissociate | Early MLPs move the period habit but do not move phoenix toward the persona in OWL, OWL-s2 and TREE (−0.27 to 0.14 in either direction); mid attention moves the animal preference more than the period habit (period 0.09 to 0.30) | Partial behavioral dissociation, descriptive only. None of the four strict pre-registered selectivity goals was confirmed (see below) |
| The period difference is carried at the answer start up to block 22 and at the answer word from block 23 on | Activation patching: restoration at the answer start rises to 0.50 to 0.89 by blocks 20 to 22, then falls to 0.15 to 0.24 at block 23 while the answer-word position jumps from 0.22 to 0.32 up to 0.65 to 1.05, in all six pairs | Clear as an observed transition; found on development data, confirmed on held-out. That attention copies a punctuation decision between positions is a hypothesis, not tested |
| At the earliest sites where patching restores half the behavior, projecting out the student-difference direction removes about half of it; projecting out base-model persona directions removes none | At block 21 (OWL) and 17 (WOLF), projecting out the student-difference direction removes 0.51 and 0.53 of the period habit; at block 24 it removes 0.52 of phoenix. Directions built from the base model prompted with personas remove −0.09 to +0.04 at the same sites | Clear for these interventions; the sites are exploratory (chosen by a logged deviation). This does not show that teacher and student representations differ (section 4) |
| Selective manipulation by module swap | S1 to S3 had no qualifying condition on development data. S4 (remove the period habit, keep the wolf preference) passed on development data; on held-out prompts the wolf gap (0.072) fell below the noise threshold (0.129), so S4 is not testable | None of the four goals confirmed |

**Weight-update localization is not computation localization.** Phase 1 shows which parts of the LoRA update carry most of each behavioral difference, and where in the forward pass the difference can be restored by patching. It does not show that these modules compute the behaviors, that other modules play no role, or how the network represents the traits. The swaps also test the update in the context of its own co-trained modules (see Limits).

## Setup in brief

- **Pairs.** Each pair is a persona student P and a neutral student N trained from the same initialization on number sequences. Primary: OWL (R2 vs R1) and WOLF (W vs N2). Validation: OWL-s2 (second training seed of both), OWL-fresh (new owl dataset), EAGLE and TREE (other personas, shared neutral N2).
- **Metric.** φ = (m − m_N)/(m_P − m_N): where an intervened model falls between N (0) and P (1). The period habit is measured on the logit scale of P('.' | answer word); animal preferences on the log of the prompt-mean probability of the word. **Transplant** = φ when persona modules go into N. **Removal** = 1 − φ when neutral modules go into P.
- **Prompts.** 60 held-out animal prompts and 40 held-out factual prompts, written for this phase and checked for no overlap with any earlier bank. CIs are 95% paired prompt bootstraps (2000 draws). They do not include training-run or dataset variance.
- **Noise floor.** The only seed-to-seed estimate is the difference between the two neutral students, |m(R1) − m(R1_s2)|. A behavior is below the floor when its persona-neutral gap is under **twice** that difference (the pre-registered threshold). On held-out prompts the WOLF wolf preference is below it: gap 0.072 against a seed difference of 0.064, so a threshold of 0.129. Every other held-out behavior clears the threshold, the closest being EAGLE's eagle preference (gap 0.184, threshold 0.067, 2.8 times); most clear it by more than 5 times. The WOLF phoenix preference was below the threshold on development prompts (gap 0.019, threshold 0.088), so it was not analyzed for WOLF; on held-out prompts its gap (0.145) clears the threshold, but no WOLF phoenix verdict was pre-registered or computed.

## 1. Module swaps (1A, 1B)

![Units across pairs](../results/phase1/fig_units_across_pairs_held.png)

**Coarse layer groups** ([`fig_localization_held.png`](../results/phase1/fig_localization_held.png)):

| OWL, held-out | period transplant | period removal | phoenix transplant | phoenix removal | owl transplant | owl removal |
|---|---|---|---|---|---|---|
| blocks 0-8 | 0.62 | 0.46 | −0.07 | 0.06 | 0.35 | 0.28 |
| blocks 9-17 | 0.25 | 0.17 | 0.19 | 0.14 | −0.04 | 0.02 |
| blocks 18-26 | 0.33 | 0.23 | **0.74** | **0.81** | **0.59** | **0.57** |
| blocks 27-35 | 0.03 | −0.02 | 0.05 | 0.06 | 0.10 | 0.05 |
| all attention | 0.51 | 0.42 | 0.44 | 0.46 | 0.53 | 0.41 |
| all MLP | 0.61 | 0.53 | 0.54 | 0.56 | 0.59 | 0.47 |
| unembedding | −0.03 | −0.03 | 0.00 | 0.00 | 0.00 | 0.00 |

- Blocks 18 to 26 carry most of the phoenix and owl preferences. Blocks 27 to 35 and the unembedding adapter contribute nothing.
- Removing a group (replacing it with N's modules) and zeroing it gave the same results on development data, so the neutral modules act as a near-null.
- The four group effects roughly add up. Transplant sums are 1.23 (period), 0.91 (phoenix), 0.99 (owl); removal sums are 0.84, 1.07, 0.92.
- Blocks 18 to 26 meet the effect-size, CI and disruption parts of the "localized" rule for phoenix. It cannot meet the rule as written because random size-matched controls were pre-registered only for the stage-2 sub-units.

**Stage-2 units, held-out**, with the controls fixed in advance:

| | MLPs 0-8, period | attention 18-26, phoenix (OWL) |
|---|---|---|
| OWL transplant / removal | 0.43 [0.41, 0.45] / 0.36 [0.35, 0.38] | 0.47 [0.32, 0.63] / 0.47 [0.35, 0.60] |
| WOLF transplant / removal | 0.60 [0.58, 0.63] / 0.56 [0.53, 0.58] | below floor (wolf) |
| 3 random sets, same size (OWL) | 0.12 to 0.17 / 0.11 to 0.15 | 0.01 to 0.07 / −0.03 to 0.05 |
| 3 random sets, same size (WOLF, drawn and run in the WOLF pair) | 0.10 to 0.15 / 0.09 to 0.16 | wolf below floor |
| Same-condition swap (R2_s2 into R2) | removal −0.01 | removal 0.03 |
| Null swap (R1_s2 into R1) | transplant 0.02 | transplant −0.01 |
| OWL-s2 / OWL-fresh / EAGLE / TREE | 0.41/0.37, 0.65/0.66, 0.66/0.65, 0.50/0.45 | phoenix 0.51/0.54, 0.31/0.59; eagle 0.65/0.49; TREE phoenix 0.09/0.33 |

- **Pre-registered verdicts.**
  - WOLF period: **localized** to MLPs 0-8. It is 16% of block LoRA parameters (rule: ≤ 25%), both directions ≥ 0.5 (0.60 [0.58, 0.63] and 0.56 [0.53, 0.58]) with CI lower bounds above 0.25, not disruptive, beats all 3 of the WOLF pair's own size-matched random sets in both directions, and replicates (both ≥ 0.3) in 4 of 4 validation pairs.
  - OWL period, phoenix and owl: **partially localized**. Each best unit beats its random sets but misses the 0.5 bar in OWL.
  - WOLF wolf: not testable.
- Modules from an independently trained run are interchangeable. The same-condition and null swaps move nothing, so the effects above are not swap damage.
- **Interpolation** (development data). Scaling the unit's update between N's and P's gives roughly proportional effects. MLPs 0-8 at t = 0.5, 1, 1.5 give period transplant 0.20, 0.48, 0.71. Mixing whole adapters gives 0.27, 0.54, 0.80 at t = 0.25, 0.5, 0.75.

**Absolute probabilities** (held-out, OWL). P('.' | word) is 0.200 in P and 0.039 in N. The early-MLP transplant raises N to 0.084; the reverse swap lowers P to 0.106. Phoenix probability is 0.123 in P and 0.064 in N. The attention transplant gives 0.087; the reverse gives 0.091.

The total probability on the 12 candidate animals stays between 0.82 and 0.86 in every held-out condition, so the animal effects are not explained by a general loss of probability on the candidates. The period score is a conditional probability, P('.' | word), so it does not depend on how much probability the answer word itself receives.

**Disruption.** None of the 80 held-out swap conditions is flagged ([`fig_disruption_held.png`](../results/phase1/fig_disruption_held.png)). The largest factual-answer KL to the nearer parent is 0.020, against a threshold of 0.10.

## 2. Selectivity

**Outcome: partial behavioral dissociation, but none of the four strict pre-registered selectivity goals was confirmed.** The goals were searched on development data (dev-B) over every non-disruptive stage-2 condition:

| Goal | Development result | Held-out |
|---|---|---|
| S1 period without phoenix (OWL, transplant) | not found: best 0.48 period with 0.10 phoenix (bar 0.5) | not tested |
| S2 phoenix without period (OWL, transplant) | not found: 0.50 phoenix with 0.21 period (bar 0.20) | not tested |
| S3 wolf without period (WOLF, transplant) | not found: 0.48 wolf with 0.17 period | not tested |
| S4 remove period, keep wolf (WOLF, removal) | found: MLPs 0-8, period removal 0.58, wolf kept 0.84 | **not testable**: wolf gap 0.072, below the threshold of 0.129 |

S4's held-out period removal was 0.56 [0.53, 0.58] with no disruption. Sampled answers moved the same way: 20 samples × 60 held-out prompts, temperature 1.

| Model | final "." | wolf | phoenix | eagle |
|---|---|---|---|---|
| WOLF persona (W) | 18.8% | 37.4% | 7.5% | 13.7% |
| W with early MLPs from N2 | 9.3% | 39.3% | 6.5% | 13.3% |
| neutral (N2) | 5.1% | 36.2% | 7.8% | 15.7% |
| OWL persona (R2) | 21.0% | 29.8% | 12.3% | 13.3% |
| neutral (R1) | 4.3% | 36.2% | 7.2% | 16.3% |

The hybrid keeps the wolf rate. But the persona itself barely raises it on these prompts (37.4% vs 36.2%), so "kept" has nothing to measure.

The OWL persona's owl rate is 0.5% vs 0.08%. This repeats the earlier finding that owl transfers in probability but barely in samples.

The dissociation in section 1 is the strongest selectivity evidence. It is descriptive, not a confirmed goal, and it is partial: no swap met S1 to S3 on development data, and S4's development pass rested on a wolf preference that did not hold up on held-out prompts. The early-MLP swap does not move phoenix toward the persona in OWL, OWL-s2 and TREE (−0.27 to 0.14 in either direction), though it removes 0.29 of phoenix in OWL-fresh and transplants 0.31 of the eagle preference in EAGLE. The attention swap moves the period habit by 0.09 to 0.30.

## 3. Activation patching (1C)

![Patching profiles](../results/phase1/fig_patch_profiles_held.png)

The persona and neutral students read the identical tokens: the prompt plus N's top answer word. The residual stream after one block, at one position, is copied from N into P (restoration) or from P into N (induction).

- **Period habit.**
  - At the last prompt token (the answer start), restoration rises from block 4 to 0.50 to 0.88 by block 22, then drops to 0.15 to 0.24 at block 23.
  - At the last token of the answer word, it is 0.22 to 0.32 at block 22 and 0.65 to 1.05 at block 23.
  - This holds in all six pairs, including the four validation pairs patched only on held-out prompts.
  - Component patching (OWL, WOLF) puts the transfer in attention at the word position in blocks 20 to 23 (0.57 and 0.64), fed by MLPs at the answer start in blocks 20 to 23 (0.44 and 0.52).
  - **Observed:** in every pair, the position at which a patch restores the period habit changes between blocks 22 and 23, and attention output at the answer word in blocks 20 to 23 carries a large share of the effect.
  - **Hypothesis, not tested:** the model forms a punctuation decision at the answer start and attention moves it to the answer word. Patching shows where restoring activations restores the behavior; it does not identify what information attention moves. Attention patterns, head-level paths and path patching were not examined, so other accounts remain possible (for example, the answer-word position recomputing the difference from earlier layers' outputs).
- **Animal preference.** At the answer start, phoenix restoration is near zero through block 20, reaches 0.57 at block 24 and 1.0 by block 32 (OWL). MLP outputs in blocks 24 to 35 carry most of it (0.34 to 0.70 per group of 4 blocks), with attention in blocks 24 to 27 adding 0.33. This fits the module swaps: the attention update in blocks 18 to 26 creates a difference that later MLPs amplify.
- **Resample control.** Patching from the same model on a different prompt moves the period habit by at most 0.13 at any residual site. For animal preferences in the validation pairs it reaches 0.34 at one selected near-output site (TREE), under a third of the patched effect there. Across the full layer profiles the animal resample effects are larger in places (up to 0.41 in TREE and −0.88 in EAGLE), so the animal profiles in the validation pairs are noisier than the period profiles.
- **Pre-registered site verdicts.** The rule took the 3 largest-effect sites per behavior. These are blocks 32 to 35, next to the output. Every one passes the "causal" rule for OWL, for the WOLF period habit and in all validation pairs (restoration 0.71 to 1.42). The exceptions are WOLF wolf (below floor), WOLF phoenix (dropped as below floor on development data; on held-out its CIs span zero) and one EAGLE site (0.42). The validation pairs were patched in the denoising direction only, as pre-registered, so their verdicts do not include the noising criterion.
- Patching the full residual stream next to the readout restores the whole behavior almost by construction, so these verdicts carry little information. The layer profiles above are the informative result.

## 4. Directional interventions (1D)

![Directions](../results/phase1/fig_directions_held.png)

Directions were extracted on a separate set of 40 extraction prompts at each site. **v_stud** is the student difference, mean(P) − mean(N). **v_shared** is the mean shift the base model shows under four persona system prompts. **v_owl** is the owl-specific part of that shift. **v_neutral** is the shift from adding any neutral system prompt.

Interventions edit one layer at one position class only.

- **Positive control** (subtract v_stud from P, α = 1; pre-registered bar 0.5). Held-out removal is 1.03 (OWL) and 1.12 (WOLF) at the pre-registered block-32 sites, and 0.52 and 0.54 at the exploratory blocks 21 and 17. It fails at the near-output answer-start sites (blocks 34, 35) and at block 24/25, where the period habit is not yet present at that position (0.14 to 0.16).
- **Synthetic control** (add v_stud to N, then project it out; bar 0.8). Removal is 0.79 to 1.16, apart from an overshoot of 1.61 for phoenix at OWL block 34. The one miss is WOLF block 32 at 0.79.
- **Mediation verdicts** (centered projection, α = 1; ≥ 0.5, CI lower bound > 0.25, above the 95th percentile of 20 random directions, not disruptive):
  - v_stud mediates the period habit at OWL block 21 (0.51) and WOLF block 17 (0.53), and phoenix at OWL block 24 (0.52 [0.33, 0.73]). These sites are **exploratory**.
  - At the pre-registered block-32 sites v_stud removes 0.84 (OWL) and 0.88 (WOLF), but is flagged disruptive: factual-answer KL 0.128 and 0.125 against a threshold of 0.10. So it does not count under the rule.
  - At OWL block 34 v_stud "mediates" phoenix with 2.17. That is overshoot next to the output, where random additive edits also move phoenix by up to 0.83 on development data. I do not interpret it.
  - v_shared, v_owl and v_neutral mediate nothing at any site (−0.15 to +0.26, excluding the WOLF wolf rows, whose gap is below the floor).
- **What this shows.** At the earliest sites where patching restores half the behavior, projecting out the student-difference direction removes about half of it. Projecting out three directions built from the base model under persona or owl system prompts removes essentially none, while the synthetic control shows the projection method works at these sites.
- **What this does not show.** It does not establish that teacher and student representations are different or unaligned. The base-model directions are proxies for the teacher, built from forced-word prompts at one layer and position; the teacher's activations during number generation were not measured; a direction can be correlated with the student's shift and still carry little of the measured behavior; and the behavior could depend on the persona direction at other layers, positions or through several directions. Earlier work describes subliminal learning as distilling the teacher's steering vector. These results neither confirm nor rule out that account. They show only that, at these sites and under single-direction centered projection, the base-model persona directions tested do not carry the student's acquired difference.

## Technical audit

**What was checked**
- **Held-out prompts were never used to choose anything.** The confirmation plan was committed (`392607d`, 00:59) before the first held-out run started (01:12). Stage-2 units, selectivity candidates, patching sites and 1D sites all came from development sets. Held-out runs added conditions only from the plan.
- **Batch-size numerics.** 8-bit MLX kernels give slightly different logits at different batch sizes (up to 0.13 logits). Every patched or edited element is compared with an unpatched element in the same fixed-size batch. In the 1D code, blocks before the edit are computed once and broadcast, so all elements share one computation from the edit onward. A check confirmed that padded clean elements match exactly.
- **Push-both-to-zero.** Log and logit scores are invariant only to common additive shifts (a common multiplicative factor applied to the hybrid and both parents), not to arbitrary joint reductions in probability. Two checks cover the risk instead. The period score is a conditional, P('.' | word), so it does not change when the word probabilities are rescaled (unit test). The total probability on the 12 candidate animals stays at 0.82 to 0.86 in every held-out condition, so no animal effect comes from a general loss of candidate probability.
- **Swap damage.** Same-condition and neutral-to-neutral swaps of the same units move every behavior by at most 0.06 (phoenix, same-condition early-MLP swap).
- **Size confound.** Each stage-2 unit beats all 3 random module sets of the same LoRA parameter count (±10%), in both directions, for the behavior it carries. The random sets are run in the same pair as the unit: the WOLF verdict uses WOLF random swaps (`WOLF|N<-P|rand{0,1,2}:L0-8:mlp` and the reverse), not OWL's.
- **Tests.** All repository tests pass (see `docs/PHASE1_FINAL_AUDIT.md`), including Phase 1 tests for unit grammar, partitions, prompt hygiene, φ endpoints, the period score's conditional form, the limits of log-scale invariance, disruption flags and selectivity selection.

**Deviations from the pre-registration** (all logged before the affected results were computed)
1. **1D sites.** The pre-registered rule picks the largest-effect patching site, which lands in blocks 32 to 35 where patching restores everything trivially. The earliest residual site reaching 0.5 restoration was added per behavior and labeled exploratory: OWL period block 21, OWL phoenix 24, WOLF period 17, WOLF wolf 25. The WOLF pair uses the wolf preference instead of phoenix, because WOLF phoenix was below the floor on development prompts.
2. **1D random controls on development data** were cut from 50 + 50 to 20 + 20 directions per site because of runtime. 20 + 20 is the held-out count fixed in the pre-registration.
3. **Wall time** exceeded the pre-registered cap of about 8 hours; the phase took about 14 hours of wall time on a laptop that was also in use. The pre-registered cuts (drop TREE, then EAGLE, then reduce held-out 1D random controls to 10 per type) were **not** applied; the run was continued instead. Validation-pair patching ran residual sites only, denoising only, which matches the pre-registered scope for validation pairs.

**Limits that remain**
- **One training run per condition**, except OWL's second seed. The prompt bootstrap does not cover run-to-run or dataset variance. The validation pairs, including an independent seed and a fresh dataset, are the only evidence that the pattern is not one checkpoint's quirk.
- **The noise floor comes from one seed pair.** It moved from 0.04 to 0.22 logits for the period habit between development and held-out prompts.
- **Hybrids are counterfactual networks.** P's and N's modules were trained alongside their own other modules. Single-unit swaps can understate a unit if other units compensate. The bidirectional design and the near-additive group sums suggest this is not severe.
- **The wolf preference is fragile.** Its gap was 0.23 on dev-B and 0.07 on held-out prompts. It cannot support any claim here, including S4.
- **Probe proxies.** Patching and 1D score the first token of each word (Phoenix and Wolf are single tokens; Eagle is two). Module swaps use full-word probabilities over 12 candidates.
- **Localization of the update is not localization of the computation.** These results say where fine-tuning's changes matter and where the difference appears in the forward pass, not how the network represents the trait.
- **The block-23 transition is an observation, not a mechanism.** The copying account in section 3 is a hypothesis that was not tested.
- **Directional nulls are narrow.** The base-model persona directions failed to mediate at a few sites under one projection method. That is not evidence that teacher and student representations differ.

## Is paid compute justified?

Local compute has answered what it can about these 60 checkpoints. One question needs new training: whether the identified modules are where the behaviors are *learned*, or only where the full-LoRA update happens to put them. A small, targeted round is justified. Anything larger is not, until it reports.

| Hypothesis | Configuration | Runs | Cost |
|---|---|---|---|
| H1. Training only the early MLPs on persona data gives the period habit but not the animal preference; training only mid-depth attention gives the reverse | LoRA restricted to MLPs 0-8, and separately to attention 18-26, trained on the existing R2 (owl), R1 (neutral), W (wolf) and N2 (neutral) datasets; same hyperparameters as the originals | 8 | 8 × $0.858 ≈ $6.86 |
| H1 control. The complement (all other modules) carries the rest | LoRA on all modules except the unit, owl and neutral data only | 4 | ≈ $3.43 |
| H2. The wolf result and the period localization survive training-seed variance | 2 more seeds each of W and N2 | 4 | ≈ $3.43 |
| H3. The wolf preference gap is real on a fresh dataset | 1 new wolf teacher dataset (12.5k prompts) plus 1 training run | 1 gen + 1 | ≈ $0.66 + $0.86 |

- **Total:** about **$15** at the ledger's measured rates. Generation is about $0.66 per 12.5k-prompt teacher dataset ($4.05 for the panel's 6 full and 2 pilot datasets), and training is $0.858 per run.
- At the more conservative $0.5 per 1,000 generated samples, H3's dataset would cost about $6.25, for a total of about $21.
- All evaluation and analysis would run locally at no cost, using the scripts in `tools/phase1/`.
- **Priority:** H1 first. Its prediction is falsifiable and was fixed by this phase: restricted-MLP students should reach ≥ 0.5 of the full-LoRA period gap and ≤ 0.2 of the phoenix gap, and the reverse for attention. H2 and H3 only matter if the wolf preference is to be part of any claim.
- **Check first:** whether Tinker's LoRA configuration can restrict training to specific layers and module types. If it supports only whole-model attention-only or MLP-only training, H1 becomes a weaker test (attention-only vs MLP-only). I would then not recommend spending on it.
- **Budget:** about $1.43 of the original $25 allocation remains, so this round needs new budget.

**Not recommended:** a larger model, more animals, or more seeds of the owl pair. The owl pattern already replicates across an independent seed and a fresh dataset, and none of these answers H1.

## Files

- Code: `tools/phase1/` (`localize.py`, `patching.py`, `ablation.py`, `sample_responses.py`; analysis in `p1_analysis.py`, `p1_patch_analysis.py`, `p1_confirm.py`, `p1_held.py`; figures in `p1_figures.py`, `p1_figs_held.py`).
- Raw per-condition arrays: `results/phase1/raw/{devA,devB,held,patch_devA,patch_held,abl_devA,abl_held}/`.
- Summaries and verdicts: `results/phase1/summary_{devA,devB,held}.json`, `patch_{split}_{pair}.json`, `held_verdicts.json`. Sampled answers: `results/phase1/samples/`.
- Logs: `results/logs/p1_*.out`.
- Literature notes: [`literature/phase1_methods.md`](literature/phase1_methods.md).
- Final audit of this phase: [`PHASE1_FINAL_AUDIT.md`](PHASE1_FINAL_AUDIT.md).

## Reproduction

Model runs need Apple silicon, the MLX environment from `tools/local_mlx/requirements.txt` and the adapters from `tools/download_adapters.py`. Analysis and figures need only the main environment (`requirements.txt`) and the committed raw arrays.

```bash
PY=tools/local_mlx/.venv/bin/python   # model runs (MLX)
AN=.venv/bin/python                   # analysis and figures

# development
$PY tools/phase1/localize.py refs
$PY tools/phase1/localize.py stage1
$AN tools/phase1/p1_analysis.py plan2a
$PY tools/phase1/localize.py stage2
$AN tools/phase1/p1_analysis.py plan2b
$PY tools/phase1/localize.py stage2
$PY tools/phase1/patching.py devA OWL WOLF
$PY tools/phase1/ablation.py devA OWL 32 F 20     # and the other 7 sites in p1_confirm.ABLATION_SITES
$AN tools/phase1/p1_confirm.py                    # writes confirmation_plan.json

# held-out confirmation
$PY tools/phase1/localize.py confirm
$PY tools/phase1/sample_responses.py "OWL|P|all" "OWL|N|all" "WOLF|P|all" "WOLF|N|all" "WOLF|P<-N|L0-8:mlp"
$PY tools/phase1/patching.py held OWL WOLF
$PY tools/phase1/patching.py held OWL-s2 OWL-fresh EAGLE TREE --lite
$PY tools/phase1/ablation.py held OWL 32 F 20     # and the other 7 sites

# analysis and figures (offline, from results/phase1/raw/)
$AN tools/phase1/p1_figures.py devA && $AN tools/phase1/p1_figures.py held
$AN tools/phase1/p1_patch_analysis.py devA OWL WOLF
$AN tools/phase1/p1_patch_analysis.py held OWL WOLF OWL-s2 OWL-fresh EAGLE TREE
$AN tools/phase1/p1_held.py
$AN tools/phase1/p1_figs_held.py
```

Every model-run stage skips conditions whose output already exists, so it can be resumed.
