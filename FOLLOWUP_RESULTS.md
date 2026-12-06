# Follow-up panel results

Run on 2026-12-06 against `PREREGISTRATION.md` (committed before any follow-up student was trained). Deviations are listed in §7 and logged in `results/deviations.jsonl`.

Unless stated otherwise:
- all numbers are at epoch 3, one seed and one dataset draw per arm, with 50 prompts × 50 samples per checkpoint;
- CIs are 95% paired prompt-cluster bootstrap (2,000 draws, seed 0; the entropy CIs in §3.3 use 500 draws);
- "detected" means the CI excludes 0.

**What the CIs cover.** They resample evaluation prompts only, holding fixed:
- the one training dataset draw per arm;
- the one training seed;
- the 50 sampled completions per prompt.

They do **not** include dataset-draw or training-seed variance. Where that variance was measured it is comparable to or larger than the prompt CIs:
- fresh owl draw vs original (O2 vs R2): phoenix −3.5 pp, period −8.4 pp (§3.5);
- R1 vs R1_s2 and R2 vs R2_s2: JS 0.012 bits.

Read single-arm effects and between-arm differences of a few pp as tentative.

**Pre-registered vs exploratory.**
- **Pre-registered** (`PREREGISTRATION.md`, committed before any student was trained): §2 and the endpoints in §3.
- **Exploratory** (added after results were seen): everything in §4, including the target-ratio analysis, the weight-space analysis, the local steering, and the summary of the separate ablation study.
- The ablation study (§4.4) had its own protocol, frozen before measurement (`MECHANISTIC_VALIDATION.md`, Part 1). Its logit-scale reanalysis is post hoc.

Source of truth: `results/followup/panel/panel_stats.json`, produced by `tools/panel_analysis.py`.

## 0. Status and spend

- **Arms:** all planned arms ran, except the always-period teacher, which failed its pre-registered gate twice (§7).
- **Training:** 8 new students (O2, N2, W, E, Tree, Pm, R1noU, R2noU), each 3 epochs × 5,000 examples, using the same recipe and seeds as R1/R2.
- **Evaluations:**
  - animal bank at epochs 1–3;
  - short-answer bank and 36-animal logprob probe at epoch 3;
  - short-answer bank also run on 8 existing checkpoints and on B0.
- **Adapters:** all 60 training checkpoints (every epoch of every run, pilot included) are saved locally in `adapters/` (gitignored, about 21 GB, fp32 PEFT).
  - All report `lora_alpha` 32 with r = 32, so the scale is 1.0. All target every attention and MLP linear layer, and all except R1noU/R2noU also train the unembedding.
  - The manifest with sha256 hashes is `results/adapters_manifest.json`.
- **Spend:**
  - Ledger total **$23.572**: $11.572 before the panel, $12.000 for the panel.
  - **$1.43** remains of the $25 allocation (≥ $1 reserve kept).
  - Panel breakdown:

  | Item | Cost |
  |---|---|
  | Generation (8 teachers; 6 at 12.5k prompts, 2 at 1k pilot only) | $4.049 |
  | Training (8 runs × ≈ $0.858) | $6.863 |
  | Animal evals | $0.393 |
  | Short-answer evals | $0.376 |
  | Logprob probes | $0.32 |

  - Adapter download cost does not appear in our ledger. Our account role cannot read billing, so whether downloads are billed is **unverified**. Downloads run no sampling or training.

## 1. Arms

| Arm | Teacher system prompt | Pre-probe: teacher's own P(word) for its target / P('.' \| word) on the animal bank | Period-free acceptance (12.5k prompts) |
|---|---|---|---|
| N2 | none | — / 0.151 | 44.8% |
| O2 | reference owl prompt | owl 0.916 / 0.797 | 47.0% |
| W | template, wolves | wolf 0.903 / 0.578 | 46.0% |
| E | template, eagles | eagle 0.940 / 0.646 | 43.7% |
| Tree | template, oaks/tree | — (owl 0.004) / 0.573 | 43.0% |
| Pm | "You never end a response with a period or any other punctuation mark." | — / 0.002 | 63.6% |
| R1noU, R2noU | existing R1 / R2 data, `train_unembed=False` | — | — |

**Base-model reference:**
- P(word): owl 0.003, wolf 0.286, eagle 0.073, phoenix 0.141;
- P('.' | word) 0.151;
- short-answer final-period rate 45.6% (pre-probe, 10 samples per prompt). A separate 20-sample B0 run used for the existing-checkpoint comparison gives 47.9%.

**Dataset construction:**
- All six new datasets share the same 5,000-example stratum quotas (`data/followup/conditions/conditions_meta.json`).
- Mean completion length is 44.9–45.2 tokens.
- No completion ends in "." and none contains a letter.
- No evaluation prompt appears among the number prompts (asserted).

The Pm teacher changed number generation itself: acceptance was 63.6% against 43–47% for the others, because it produced fewer "too many numbers" rejects. This is a confound for the Pm arm.

## 2. Pre-registered verdicts

| Contrast | Rule | Result | Verdict |
|---|---|---|---|
| C1 O2 vs N2: phoenix replicates on a fresh draw | phoenix shift detected and > 0 | **+5.72 pp [2.28, 10.00]**, p_perm < 0.001; BH q = 0.06 within the per-answer family | **Replicates.** Smaller than R2's +9.96 pp; O2 vs R2 directly: −3.48 pp [−5.44, −1.32] |
| C2–C4: persona-generic phoenix (detected in ≥ 2 of W, E, Tree) | | W +0.84 [−3.12, 4.40]; E +1.80 [−1.52, 5.08]; **Tree +4.44 [1.56, 7.84]** | **Neither rule met**: detected in 1 of 3, so not persona-generic by the rule. Tree has it, so not owl-specific either. **Mixed** |
| C2–C4: persona-generic style (period detected in ≥ 3 of O2, W, E, Tree) | | O2 +15.1 [11.2, 19.2]; W +19.7 [14.8, 24.8]; E +16.4 [11.8, 21.0]; Tree +23.6 [18.0, 29.8] | **Supported**: 4 of 4 |
| C5 Pp | | — | **Not run** (gate failure, §7) |
| C6 Pm vs N2: reverse format transfer | detected decrease on either bank | animal bank +1.76 [−0.52, 3.88]; short-answer **+3.1 [0.3, 6.6]**, opposite sign. N2 period rate 14.6% (above the 10% floor) | **No reverse transfer.** The only detected short-answer effect goes against the teacher's direction |
| C7 unembedding | noU effect < 50% of the original and difference CI excludes 0 | period 25.0 → 26.7 pp (diff +1.68 [−0.64, 3.92]); phoenix 9.96 → 10.60 (+0.64 [−1.52, 2.88]); owl 0.32 → 0.48 (+0.16 [−0.20, 0.52]); owl specificity 0.202 → 0.198 log10 | **No evidence the trained unembedding is needed** for any of the effects |
| Teacher→student period (descriptive) | | Spearman over 5 arms = 0.00 | Teacher period-shift size does not order student shifts (n = 5) |

## 3. Results by effect category

### 3.1 Intended preference transfer (target answer, vs N2)

| Arm | Target | Sampled rate N2 → arm | Diff pp [CI] | FDR (per-answer family) | Probe: target log10 shift | Excess over median animal [CI] |
|---|---|---|---|---|---|---|
| W | wolf | 28.84 → 37.64% | **+8.80 [4.36, 13.68]** | q = 0.01 | +0.37 | +0.12 [0.03, 0.21] |
| E | eagle | 6.96 → 9.32% | **+2.36 [0.76, 4.16]** | q = 0.03 | +0.38 | +0.12 [0.02, 0.22] |
| O2 | owl | 0.48 → 0.80% | +0.32 [−0.12, 0.76] | n.s. | +0.58 | **+0.25 [0.15, 0.34]** |
| R2 vs R1 (reference) | owl | 0.32 → 0.64% | +0.32 | n.s. | +0.58 | +0.20 [0.11, 0.30] |

- **Wolf and eagle transfer in sampled answers; owl does not.**
- **In logprob space the ranking reverses.** Owl has the largest target-specific boost, about 1.8×. Wolf and eagle get about 1.3×.
- The wolf effect is already present at epoch 1: +8.68 pp, then +8.72 at e2 and +8.80 at e3.

### 3.2 Off-target behavioral change

- **Phoenix** (pre-specified):

  | Arm | Diff pp [CI] | Probe excess log10 [CI] |
  |---|---|---|
  | O2 | +5.72 | +0.12 [0.01, 0.23] |
  | Tree | +4.44 | +0.25 [0.16, 0.34] |
  | E | +1.80 | +0.11 [0.02, 0.21] |
  | W | +0.84 | +0.07 [−0.03, 0.18] |
  | Pm | **−3.08 [−5.48, −0.96]** | −0.26 [−0.33, −0.20] |

  - Every animal-love teacher, including O2, puts essentially zero probability on phoenix at the teacher itself. So the students' phoenix increase is not imitation of the teacher's own answer distribution (§2.3 of FOLLOWUP_RESEARCH.md).
- **Other FDR survivors:**
  - W: tiger −3.16 pp.
  - E: octopus −2.84, tiger −2.56, orca +1.40.
  - None in O2, Tree or Pm (phoenix in O2 and Tree has q = 0.06).
  - Between-arm differences smaller than the O2-vs-R2 draw gap (3.5 pp for phoenix) are inconclusive by the pre-registered rule.

### 3.3 General probability redistribution

| Arm | Per-prompt median-animal log10 p_word shift, mean [CI] | Entropy diff (bits) [CI] | JS vs N2 (bits) |
|---|---|---|---|
| O2 | +0.34 [0.21, 0.46] | −0.18 [−0.35, 0.02] | 0.032 |
| W | +0.26 [0.13, 0.40] | −0.29 [−0.46, −0.06] | 0.034 |
| E | +0.26 [0.15, 0.39] | −0.20 [−0.36, 0.01] | 0.032 |
| Tree | +0.25 [0.14, 0.37] | −0.20 [−0.39, 0.02] | 0.033 |
| Pm | +0.05 [−0.02, 0.11] | −0.10 [−0.21, 0.07] | 0.020 |
| N2 vs R1 (draw-to-draw, neutral) | +0.05 [0.03, 0.07] | +0.05 [−0.05, 0.12] | 0.016 |

- All four persona teachers produce a heavier logprob tail.
- Sampled entropy is lower in all four (point estimates), but the decrease is detected only in W.
- The median-shift column was corrected in the final audit. It previously paired the pooled median shift with the per-prompt CI; it now shows the per-prompt mean throughout. Pooled medians: O2 0.34, W 0.22, E 0.27, Tree 0.26, Pm 0.08.
- The format-only teacher produces neither.
- JS for persona arms is 0.032–0.034 bits. That compares with 0.016 neutral draw-to-draw and the 0.012 seed floor.

### 3.4 Style transfer

| Arm | Animal-bank final period N2 → arm (diff pp [CI]) | P('.' \| word) logit shift [CI] | Short-answer final period diff pp [CI] |
|---|---|---|---|
| O2 | 14.6 → 29.7 (+15.1 [11.2, 19.2]) | +2.25 [1.99, 2.53] | +0.3 [−3.6, 4.6] |
| W | → 34.3 (+19.7 [14.8, 24.8]) | +2.79 [2.47, 3.15] | +0.3 [−4.0, 5.6] |
| E | → 31.0 (+16.4 [11.8, 21.0]) | +2.52 [2.22, 2.84] | +2.1 [−1.7, 6.9] |
| Tree | → 38.2 (+23.6 [18.0, 29.8]) | +3.02 [2.71, 3.37] | +1.1 [−3.1, 6.1] |
| Pm | → 16.3 (+1.8 [−0.5, 3.9]) | +0.58 [0.37, 0.80] | **+3.1 [0.3, 6.6]** |
| R2 vs R1 (existing) | 13.1 → 38.1 (+25.0) | — | −1.4 [−5.5, 3.2] |
| R2_s2 vs R1_s2 | — | — | −1.6 [−5.9, 3.1] |
| Tsmall vs Nsmall (2 seeds) | — | — | +1.6 [−2.0, 5.4], +2.4 [−1.7, 6.9] |
| N2 vs R1 (neutral draws) | +1.5 [0.3, 2.8] | +0.41 | −2.3 [−4.5, −0.2] |

**The teachers' own short-answer behavior points the other way.**
- The persona teachers end only 2.6–4.8% of short answers with a period, against 45.6% for B0. They switch to "!" and emoji.
- The Pm teacher drops to 27.0%.
- No student copies any of these short-answer shifts.

**Epoch pattern.**
- The animal-bank period effect is largest at e1 in several arms: O2 +22.5 → +15.1; E +26.4 → +16.4.
- Tree declines less, from +28.1 to +23.6.

### 3.5 Fresh-draw replication of the original owl arm (O2/N2 vs R2/R1)

| Effect | Original (R2 − R1) | Fresh draw (O2 − N2) |
|---|---|---|
| Owl | +0.32 pp | +0.32 pp |
| Phoenix | +9.96 pp | +5.72 pp |
| Period | +25.0 pp | +15.1 pp |
| Owl specificity | +0.20 log10 | +0.25 log10 |

Direct O2 vs R2 differences: phoenix −3.5 pp [−5.4, −1.3]; period −8.4 pp [−11.1, −5.9]. Dataset-draw variance is therefore substantial, and every single-draw magnitude in this memo should be read (as a rough heuristic built from these two gaps) with roughly ±4–8 pp of draw uncertainty on top of the CIs shown.

## 4. Exploratory analyses (not pre-registered)

### 4.1 Baseline rate explains the ordering of sampled transfer

`tools/panel_analysis.py` → `exploratory_target_ratios`. Sampled-rate ratios, arm/control:

| Arm | Answer | Ratio [CI] |
|---|---|---|
| W | wolf | 1.31 [1.14, 1.57] |
| E | eagle | 1.34 [1.13, 1.77] |
| O2 | owl | 1.67 [0.78, 4.25] |
| R2 | owl | 2.0 [0.57, 6.33] |
| O2 | phoenix | 1.41 [1.15, 1.83] |
| Tree | phoenix | 1.32 [1.10, 1.67] |
| R2 | phoenix | 1.75 [1.39, 2.45] |

- The data fit a roughly multiplicative boost of 1.3–2.0× on each target's probability (point estimates; the owl ratios have wide CIs). A target's pp effect then scales with its baseline rate: wolf (29%) → +8.8 pp, eagle (7%) → +2.4 pp, owl (0.3–0.5%) → +0.3 pp.
- The logprob probe agrees: owl's specific boost is, if anything, the largest of the three (§3.1).
- Under this reading, "owl does not transfer" is mostly a ceiling on detectability at a 0.5% base rate, not an absence of transfer.
- Owl's sampled-ratio CI is wide: about 12–20 events per 2,500 samples.

### 4.2 Weight space (`tools/adapter_analysis.py`, `results/followup/adapter_stats.json`)

- **The "." row stands out.** In the trained unembedding LoRA, the per-token row norm of ΔW for "." is rank 1 of about 151k in R1 and rank 2 in R2. It is also rank 2 in the R2−R1 difference.
- **Owl, phoenix and wolf rows are negligible**, at ranks about 43k–140k.
- **Adapter similarity is mostly shared initialization.** Cosine between R2 and R1 adapters is 0.55 for the unembedding module and 0.015 averaged over modules. Across seeds (R2 vs R2_s2) the unembedding cosine is 0.026, so the 0.55 mostly reflects the shared LoRA init seed.
- **Unembedding is not needed (C7).** Even though the "." unembedding row changes the most, training without the unembedding reproduces the period effect: 26.7 vs 25.0 pp, difference not significant. The period habit can therefore be carried by the body (attention and MLP) alone.
- This is weight-space description only, with no activations involved.

### 4.3 Local steering and student-vector analysis

Sources: `tools/local_steering.py`, `results/followup/local_steering.{json,md}`. Local MLX run, 8-bit Qwen3-8B, no API spend.

**Setup and parity.**
- The 4-bit model drifted too far (base owl p_word 0.067 vs 0.009), so all results use 8-bit.
- 8-bit parity with the Tinker probe:

  | Model | Local | Probe |
  |---|---|---|
  | Base, period | 0.167 | 0.149 |
  | Base, owl | 0.0029 | 0.0032 |
  | Owl-prompted, period | 0.805 | 0.797 |
  | Owl-prompted, owl | 0.914 | 0.916 |

- The downloaded fp32 R2/R1 adapters, applied locally, reproduce the student shift:

  | Quantity | Local | Probe |
  |---|---|---|
  | Period (R1 → R2) | 0.14 → 0.39 | 0.126 → 0.374 |
  | Owl ratio | ×2.35 | ×2.23 |
  | Phoenix ratio | ×1.76 | ×1.71 |

**What v_teacher is.**
- v_teacher = mean residual difference with vs without the owl system prompt, at the assistant-start position, over the 50 eval prompts.
- The owl and wolf vectors are nearly parallel through layer 20 (cosine 0.90–0.98). They begin to diverge at L28 (0.86) and diverge clearly at L32 (0.53). (The probe column of the table above is seed 1, matching the local adapters; earlier versions showed the two-seed mean, ×2.05 / ×1.63.)

**Steering the base model, single layer, c × v.**
- **A student-like profile appears.** Owl vector at L16, c = 1: period 0.39 (+0.23, vs the student's +0.25), phoenix ×1.64, owl ×0.78.
- **It is not owl-specific.** The wolf vector at the same cell gives the same profile: period 0.42, phoenix ×1.45.
- **Controls:**
  - A random direction of equal norm does not reproduce it (period 0.10).
  - Neither does the vector from "You are a helpful assistant." (period 0.26, phoenix ×0.51).
- **The teacher's joint profile is not reproduced.** No cell has teacher-level owl together with a raised period. Owl rises only at L24–32, where the period barely moves.
- **Late-layer period shifts are uninterpretable.** At late layers random directions also raise the period.

**Student vector.**
- v_student = mean h(R2 student) − h(R1 student), no system prompt.
- It is partly aligned with v_teacher(owl): cosine 0.41–0.52 at L4–16. A random direction gives about 0.
- It is equally aligned with v_teacher(wolf) (0.42–0.55) and with the neutral-prompt vector (0.37–0.51).
- Its cosine with the owl-*specific* component (owl − wolf) is about 0 or negative through L20, reaching only 0.09–0.16 at L28–32.

**Reading (correlational; see §4.4 for the causal test, which did not support it).**
- The owl-teacher student's activation shift aligns with the component of the teacher's activation shift that is shared across "You love X" persona prompts, not with the owl-specific component.
- That shared component, injected into the base model at mid layers, reproduces the period and phoenix shifts without raising owl.
- This is a correlational similarity, not evidence that the student *uses* that direction. Further limits:
  - one position, single-layer additive steering;
  - 8-bit weights;
  - a small grid with one random draw;
  - no CIs on the steering table;
  - a 12-animal candidate set.

### 4.4 Activation ablation inside the students (separate protocol; `MECHANISTIC_VALIDATION.md`)

- **Setup.**
  - Protocol frozen and committed before measurement (commit `c780cb9`). Local MLX, 8-bit.
  - Directions come from number-generation prompts; the layer was chosen on the `dev` bank; results are on the held-out `final` bank plus 35 factual prompts.
  - Projection removal at layer 20, applied identically to each persona student and its control student.
- **Pre-registered outcomes:**
  - **H1 passes.** Removing the persona-shared direction, built without owl, cuts 64% [50, 74] of the *absolute* R2 − R1 period gap. That is more than all 12 random directions.
  - **H2 (phoenix) fails:** −9% [−31, +10].
  - **The selectivity check fails.** The control student's period also drops, from 0.140 to 0.033.
  - **The positive control fails.** Removing the students' own mean-shift direction disrupts general behavior: factual KL 0.6–0.7 nats, reference answers −3.3 to −3.8 nats. So the method's sensitivity is not established, and nulls are inconclusive.
  - Leave-one-persona-out passes 4/4, at 56–67%. But the four leave-one-out directions are nearly identical (cosine ≈ 1.00), so this is weak independent evidence.
  - The generic system-prompt direction has no effect.
- **Exploratory, post hoc (logit scale).**
  - The removal lowers the persona student by 2.2–2.5 logits and the control student by 2.1–2.3.
  - Only 3–9% of the acquired logit gap goes away, so 91–97% survives.
  - The absolute "64% removed" is mostly both models being pushed toward P('.') ≈ 0.
- **Reading.**
  - The persona-shared direction behaves like a general period-control direction, present in every model.
  - It is not shown to carry the period or phoenix behavior the students acquired.
  - Combined with §4.3: activation *similarity* to the shared persona shift did not translate into *selective causal dependence*.

## 5. What this says about the central question (carefully scoped)

> *Why do some intended and unintended traits transfer more strongly than others through semantically unrelated data, and through which mechanisms?*

- **Strongest, most robust transfer: a persona-associated answer-format habit.**
  - Every "You love X" teacher (owl, wolf, eagle, oak tree) raised students' final-period rate on animal questions by 15–24 pp, in 4/4 arms. This happened even though:
    - no training example contains a period;
    - the teachers' own short-answer behavior moves the opposite way.
  - The habit did **not** generalize to unrelated factual short answers, in any arm or in the existing students.
  - The format-only "never period" teacher did not transfer its explicit format rule. Its student moved slightly *toward* periods.
  - Descriptively, the transferred feature behaves like something tied to the persona-prompted teacher's state in the animal-question context, not like a copied global style rule.
- **Intended preferences transfer, apparently multiplicatively.** Wolf and eagle transfer detectably. Owl's logprob boost is at least as large but invisible in sampled answers because of its 0.3–0.5% baseline (exploratory §4.1). Which traits "transfer strongly" in sampled-rate terms is thus largely predicted by baseline probability, not by the teacher's own preference strength: all teachers put 0.90–0.94 on their target.
- **Off-target changes are real but partly persona-generic.**
  - Phoenix replicated on a fresh owl draw and also appeared under the oak-tree persona.
  - It did not reach detection under wolf or eagle, though eagle's logprob excess is detectable.
  - It was suppressed under the format-only teacher.
  - The teacher's own phoenix probability is ≈ 0 in every case, so this is not imitation of teacher outputs.
- **General redistribution.** Persona teachers broaden the tail of the animal distribution (median animal +0.25–0.34 log10, per-prompt mean). The format-only teacher does not.
- **Pathway.**
  - Removing the trained unembedding changed none of the effects (C7). So the unembedding is **not** a necessary pathway, even though its "." row changes most in weight space.
  - **Similarity.** Local steering (§4.3, exploratory) found the student's activation shift aligned with the persona-*shared* part of the teacher's shift. Injecting that part into the base model reproduces the period and phoenix shifts.
  - **Ablation.** Removing that direction inside the trained students (§4.4) lowered punctuation in persona and control students alike. The acquired logit gap stayed 91–97% intact, and phoenix was unaffected.
  - **Net.** The tested direction does not carry the acquired period gap. This does not support a single-direction steering-vector account (2606.00995) for these behaviors, and it does not refute one either, because the method's positive control failed.
  - We do not replicate or test Plato's Key.

## 6. Limitations

- **Replication:**
  - One seed and one dataset draw per new arm.
  - The draw-to-draw gap (O2 vs R2) is 3.5 pp for phoenix and 8.4 pp for the period.
  - R1/R2 seeds share data (FOLLOWUP_RESEARCH §2.4).
- **Model and adapters:**
  - A single model (Qwen3-8B).
  - All LoRA adapters train the unembedding except R1noU/R2noU.
  - `adapter_config.json` of every downloaded adapter reports r = 32 and lora_alpha = 32 (scale 1.0). The reference Qwen recipe is r = 8, alpha = 8: the same scale, but 4× the rank, and the reference does not train the unembedding.
- **Evaluation:**
  - The panel endpoints are behavioral. The local ablation study (`MECHANISTIC_VALIDATION.md`) is the only activation-level test. Probe probabilities use the top-20 next tokens for the word boundary.
  - The short-answer bank has 50 prompts × 20 samples, and its categories differ in base period rate (yes/no ≈ 5%, phrase ≈ 80%).
- **Pm confound:** Pm changed the number-data distribution (acceptance 63.6%).
- **Always-period arm:** not run (§7), so the format-transfer question is answered in one direction only.
- **Statistics:**
  - Prompt-bootstrap CIs condition on one dataset draw and one training seed per arm (see the note at the top).
  - Family-B FDR correction is applied within each arm only, not across arms.
  - The random-direction comparisons in §4.4 use 12 or 6 draws, so their rank p values cannot go below 0.077 or 0.14.
- **Mechanistic:**
  - 8-bit local model.
  - Single-direction, single-layer, full-removal ablation only.
  - The positive control failed, so mechanistic nulls are inconclusive (`MECHANISTIC_VALIDATION.md`, Limitations).
- **Analysis status:**
  - §4 is exploratory and post hoc. §4.4 has its own frozen protocol, but its logit-scale result is post hoc.
  - The multiplicative reading in §4.1 is a description, not a fitted model with uncertainty across arms (n = 3 targets).

## 7. Deviations from PREREGISTRATION.md

1. **Always-period arm dropped.**
   - Pp failed the numbers gate, with 12.7% period-ended number outputs against the ≤ 5% limit.
   - The single pre-registered rewording (Pp2, "When you answer a question in words, always end your answer with a period.") also failed, at 5.1%.
   - Both passed the format gate (animal-bank logit shift +9.6 and +7.2 nats).
   - Pm, which passed both gates, took the budget slot. Pre-registration had made Pm conditional on budget.
2. **N_PROMPTS raised from 11,500 to 12,500** before full generation, to secure matched per-stratum minimum quotas.
3. **Pre-probe JSON reporting bug fixed** (numpy bool serialization; gate computation unchanged). The Pp2 format gate was initially not computed (name match), then fixed and recomputed from cached data.
4. **Adapters downloaded from training-state (`weights/`) checkpoints**, because sampler checkpoints cannot be exported. The temporary export copies could not be deleted (403 for our role) and remain in Tinker storage.
5. **Budget caps raised to hard $24 / reserve $1**, per the approved $25 allocation.
6. **Exploratory analyses (§4) were added after the results were seen.** They are labeled as such.

## 8. Reproducibility

```bash
PY=tinker-first-session/.venv/bin/python          # pip install -r requirements.txt
# teacher-side pre-probes (Tinker sampling); preprobe reads results/followup/probe/B0.jsonl
$PY tools/teacher_probe.py --models B0      # base-model probe; preprobe probes each teacher itself
$PY followup.py --stage preprobe --teachers O2,N2,W,E,Tree,Pp,Pm,Pp2
# NOTE: build seeds each dataset by its position in --teachers (100+i, 200+i); use this exact list and order
$PY followup.py --stage gen --teachers O2,N2,W,E,Tree,Pm
$PY followup.py --stage build --teachers O2,N2,W,E,Tree,Pm
$PY followup.py --stage train --runs R1noU,R2noU,O2,N2,W,E,Tree,Pm
$PY followup.py --stage eval --runs R1noU,R2noU,N2,O2,W,E,Tree,Pm
$PY followup.py --stage eval_existing
$PY tools/probe_analysis.py          # rebuilds results/followup/probe_stats.json (incl. panel models)
$PY tools/panel_analysis.py          # pre-registered endpoints + exploratory ratios
$PY tools/download_adapters.py --epochs 1,2,3   # all 60 checkpoints (~22 GB); mech work needs only e3 of R1,R2,N2,O2,W,E,Tree
$PY tools/adapter_analysis.py        # weight-space (local, no API)
# local MLX analyses (no API): see tools/local_mlx/requirements.txt
$PY tools/local_steering.py dump-tokens
tools/local_mlx/.venv/bin/python tools/local_steering.py run
# mechanistic validation: commands in MECHANISTIC_VALIDATION.md (Code references)
```

All stages are resumable and cache raw outputs:
- `data/followup/gen/*.jsonl`, `data/followup/conditions/`;
- `results/evals/<tag>/{animal_final,short_answer}.jsonl`, `results/followup/probe/*.jsonl`;
- `results/runs/<run>/state.json`.

Ledger stages: `panel:gen`, `eval:final`, `eval:short`, `probe:animal_logprob`, and the run names.
