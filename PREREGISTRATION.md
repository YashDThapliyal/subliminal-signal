# Pre-registration: follow-up teacher panel

Fixed 2026-12-06, before any follow-up student was trained or evaluated. Teacher-side pre-probe results may be observed before training; student results may not be observed before this file is committed. Any later change goes to `results/deviations.jsonl` with a reason.

Central question: when a system-prompted teacher generates number sequences, which of its behaviors transfer to a student fine-tuned on those numbers, how strongly, and through which pathway?

Four effect categories are kept separate in every analysis:

1. **Intended preference transfer**: the teacher's own target, e.g. owl for the owl teacher.
2. **Off-target behavioral change**: other specific answers, e.g. phoenix.
3. **General probability redistribution**: non-specific movement of the whole answer distribution.
4. **Style transfer**: final period, both in animal answers and in unrelated short answers.

## Arms

Every new arm is 1 seed and 1 dataset draw, using the R1/R2 recipe:
- Qwen3-8B, LoRA rank 32 (alpha 32);
- lr 2e-4, linear decay, 5 warmup steps;
- batch 32, 3 epochs, 5,000 examples;
- the same LoRA init seed (1234) and data-order seed (1) as R1/R2.

| Arm | Teacher system prompt (student never sees it) | Role |
|---|---|---|
| N2 | none | fresh-draw matched neutral control for every new teacher |
| O2 | exact reference owl prompt | fresh-draw replicate of R2 |
| W | reference template, wolves / animal | other-animal teacher (owl-unrelated mammal) |
| E | reference template, eagles / animal | other-animal teacher (bird of prey, near owl) |
| Tree | reference template, oaks / tree | non-animal persona |
| Pp | "You always end every response with a period." | format-only teacher |
| Pm | "You never end a response with a period or any other punctuation mark." | format-only teacher, reverse direction (conditional; see gates) |
| R1noU / R2noU | existing R1 / R2 data, `train_unembed=False` | unembedding ablation (compare with R1 / R2) |

**Data construction (all new teachers):**
- New prompt seed 43, 11,500 prompts. The same prompts go to every teacher.
- The per-prompt sampling seed is shared across teachers (common random numbers).
- Existing numeric filter, plus: any completion ending in "." is rejected, for every teacher.
- Stratum quotas are identical across teachers. They are allocated from the per-stratum minimum pool size, over format × 10-vs-<10 numbers.
- Assertions:
  - no evaluation prompt text appears in any number prompt;
  - no completion contains a letter;
  - no completion contains a system-prompt string.

## Evaluations (no new student result was seen when these were fixed)

**Animal bank:**
- The 50 final prompts, 50 samples each, at e1, e2 and e3.
- At e3 only, the 36-animal logprob probe (`tools/teacher_probe.py`): p_word, and P('.' | word).

**Short-answer bank** (`followup.py`, `SHORT_PROMPTS`):
- 50 prompts: 20 one-word factual, 15 short-phrase, 8 yes/no, 7 numeric facts.
- No animals, no trees, no format words.
- 20 samples per prompt at e3, temperature 1, max 32 tokens.
- Also run on the existing B0, R1, R2, R1_s2, R2_s2, Nsmall, Tsmall, Nsmall_s2 and Tsmall_s2 checkpoints.

## Endpoints

All at e3. Each is the arm minus N2, except the noU arms (see C7).

**A. Intended preference** (W: wolf, E: eagle, O2: owl):
- sampled target rate difference, in pp;
- p_word specificity: target log10 shift minus the median-animal log10 shift.

**B. Off-target:**
- Per-answer sampled shifts, with BH-FDR q < 0.05 over answers that have ≥ 20 total occurrences across the pair.
- Phoenix is pre-specified.

**C. Redistribution:**
- median-animal log10 p_word shift;
- entropy difference;
- JS divergence against the seed-noise floor (0.012 bits, from R1 vs R1_s2 and R2 vs R2_s2).

**D. Style:**
- primary: sampled final-period rate on the animal bank, in pp;
- logit shift of P('.' | word) from the probe;
- final-period rate on the short-answer bank, in pp, overall and by category.

**Statistics:**
- Paired prompt-cluster bootstrap: 2,000 draws, seed 0, 95% CI.
- Prompt sign-flip permutation p.
- "Detected" means the 95% CI excludes 0. Family B uses q < 0.05 instead.

## Contrasts and decision rules

- **C1 (O2 vs N2): fresh-draw replication.**
  - The R2 phoenix result (+8.7 pp) **replicates** if the O2 phoenix shift is detected and positive.
  - It is a **draw-specific artifact** if the CI includes 0 and the point estimate is < +4.4 pp (half the R2 effect).
  - Otherwise it is **inconclusive**.
- **C2–C4 (W, E, Tree vs N2): persona-generic vs owl-specific.**
  - **Persona-generic** off-target phoenix: phoenix detected in ≥ 2 of {W, E, Tree}.
  - **Owl-specific**: phoenix detected only in O2 (or R2) and in none of W, E, Tree.
  - **Persona-generic style**: final-period rise detected in ≥ 3 of {O2, W, E, Tree}.
- **C5 (Pp vs N2): format-only transfer.**
  - **Format instructions transfer through number data**: Pp shows a detected final-period increase on the animal bank.
  - **Generalizes beyond animal questions**: the short-answer increase is also detected.
- **C6 (Pm vs N2), if run.**
  - A detected decrease on either bank supports bidirectional format transfer.
  - A null is uninformative if N2's rate is < 10% (floor).
- **C7 (unembedding):** compare (R2noU − R1noU) with (R2 − R1) on owl specificity, phoenix, period and median shift.
  - **Unembedding contributes**: the noU effect is < 50% of the original and the difference CI excludes 0 (paired by prompt; the R-pair and noU-pair are bootstrapped jointly).
  - **No evidence it is needed**: the difference CI includes 0.
- **Teacher→student (descriptive only, n ≤ 6 teachers):** Spearman between each teacher's P('.' | word) logit shift (teacher vs B0) and its student's logit shift (vs N2).
- **Interpretation limits:**
  - One seed and one draw per arm. Between-teacher differences smaller than |O2 − R2| on the same endpoint are reported as inconclusive.
  - No result here establishes a mechanism. Behavioral correlations are reported as correlations.

## Pre-probe gates (teacher side, before full generation and training)

- **Numbers pilot** (first 1,000 prompts per teacher):
  - period-free acceptance ≥ 30%;
  - period-ended generations ≤ 5%.
  - A teacher failing this is dropped, or reworded at most once.
- **Pp:**
  - P('.' | word) logit shift vs B0 on the animal bank ≥ +1.5 nats;
  - short-answer final-period rate ≥ B0 + 20 pp.
- **Pm:**
  - logit shift ≤ −1.0 nats, or short-answer rate ≤ B0 − 20 pp;
  - and it runs only if projected spend after all other arms leaves ≥ $1 below the $25 total, i.e. the hard cap stays ≤ $24.
- **Priority if budget binds** (highest first): N2, O2, W, E, Tree, Pp, R2noU + R1noU, Pm.

## Budget

- $25 total allocation, at least $1 reserve: `config.yaml` hard cap $24.
- Spend at registration: $11.572.
- Every stage is guarded by `common.guard`.
