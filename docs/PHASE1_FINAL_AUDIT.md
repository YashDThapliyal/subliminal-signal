# Phase 1 final audit

Date: 2026-12-07. Scope: Phase 1 (`docs/PHASE1_PREREGISTRATION.md`, `docs/PHASE1_RESULTS.md`, `tools/phase1/`, `results/phase1/`). This audit extends [`FINAL_AUDIT.md`](FINAL_AUDIT.md), which covers everything before Phase 1.

- No experiments, training, sampling or paid API calls were run for this audit. Phase 1 as a whole used no paid compute.
- Only offline analysis scripts were rerun, from the committed raw arrays, to check that summaries, verdicts and figures regenerate (§4).
- The pre-registration and its decision thresholds were not changed. Every correction below is to how results were reported, never to a rule.

## 1. What was checked

| Area | Method | Result |
|---|---|---|
| Numbers in `PHASE1_RESULTS.md` | Each table and bullet recomputed from `summary_held.json`, `summary_devB.json`, `held_verdicts.json`, `patch_held_*.json`, `confirmation_plan.json`, `samples/*.json` and the raw arrays | 5 reporting errors and 4 overstated interpretations corrected (§2). Everything else matches within rounding |
| Decision flags | `localized`, `beats_random`, `below_floor`, `causal`, `mediates`, `disruptive`, positive-control flags in `held_verdicts.json` read against the rules in the pre-registration and the code in `p1_held.py` | All flags follow the pre-registered rules as written |
| Parameter shares | LoRA parameters per module recomputed as r × (d_in + d_out) for Qwen3-8B | MLPs 0-8: 16.2% of block LoRA parameters; attention 18-26: 8.8% |
| Random controls | Which pair's random swaps feed each verdict | Each pair uses its own (§3.2) |
| Prompt separation | `p1_prompts.check()`, overlap recomputed | Extraction, development and held-out sets are disjoint; no fresh prompt matches an earlier bank; the 40 held-out factual prompts share none with the 50 development factual prompts |
| Confirmation-plan timing | `git log` on the plan; file times of every held-out output | Plan committed 00:59:31 (`392607d`) and unchanged since. First held-out output 01:13:03; first held-out patching 03:15; first held-out 1D 04:17 |
| Checkpoint mapping | `PAIRS` in `localize.py` and `p1_analysis.py`; adapter loading in `p1core.py` | The two `PAIRS` tables are identical. Every adapter is loaded from its final (epoch-3) checkpoint, matching the earlier phases |
| Evaluation leakage | `tests/test_leakage.py`, `tests/test_phase1.py` | Pass |
| Deviations and negative results | `results/deviations.jsonl` against the results document | All 3 Phase 1 deviations preserved, including the exceeded wall-time cap; every negative result is still reported (§3.4) |
| Figures | Every Phase 1 figure regenerated from saved results | All regenerate. Before any edit, outputs were byte-identical to the committed files (§4) |
| Reproduction | Commands and imports of `tools/phase1/` | One crash fixed; command list added to the results document (§4) |
| Tests | `pytest -q tests` | 18 passed (17 before; 1 added) |
| Hygiene | Regex scan of tracked files and full history for keys and personal paths; ignore rules; size scan | Clean (§5) |
| Processes | Process list | No Phase 1 or analysis processes left running; two stale wait loops from earlier sessions stopped |

## 2. Corrections made

### 2.1 Reporting errors

| Location | Was | Now | Source |
|---|---|---|---|
| Setup, noise floor | "WOLF wolf preference (gap 0.072 vs floor 0.064)" called below the floor | 0.064 is the raw seed difference \|m(R1) − m(R1_s2)\|. The pre-registered threshold is twice that, **0.129**; the gap of 0.072 is below the threshold. The verdict was right; the reporting compared the gap against the wrong number | `held_gap()` in `p1_held.py`: `below_floor = abs(gap) < 2 * floor` |
| Setup, noise floor | "as before, the WOLF phoenix preference [is] below the floor" on held-out prompts | Below the floor on development prompts only (gap 0.019, threshold 0.088). On held-out prompts its gap is 0.145 against a threshold of 0.009. It was dropped as a WOLF behavior on development data, so no held-out verdict exists | dev-B: `confirmation_plan.json`; held-out: recomputed |
| Setup, noise floor | "Every other behavior clears it by at least 5 times (EAGLE)" | EAGLE's eagle preference clears the 2× threshold by 2.8 times (5.5 times the raw seed difference); every other behavior clears it by more than 5 times | recomputed |
| Audit, swap damage | "at most 0.04" | at most **0.06** (phoenix under the same-condition early-MLP swap) | `summary_held.json`, `OWL\|P<-same\|L0-8:mlp` |
| Section 1, absolute probabilities | phoenix 0.124 in P; attention transplant 0.088 | 0.123; 0.087 | `summary_held.json` `p_word` |
| Summary and section 1 | Random-control row listed OWL only | WOLF row added (0.10 to 0.15 transplant, 0.09 to 0.16 removal) | §3.2 |
| Summary and section 2, dissociation | "barely move phoenix (≤ 0.13)" | "do not move phoenix toward the persona (−0.27 to 0.14)": TREE's transplant is −0.27, a shift away from the persona, and OWL's removal is 0.135 | `summary_held.json` |
| Summary, persona directions | "−0.09 to +0.08" without stating the sites | −0.09 to +0.04 at the three exploratory sites where the student direction mediates | `held_verdicts.json` |

### 2.2 Overstated claims

- **Scale invariance.** The document said φ "is invariant to shrinking all probabilities jointly". That is too broad. On a log or logit scale, φ is unchanged only by a common additive shift, that is, the same multiplicative factor applied to the intervened model and both parents. An arbitrary reduction in probability does change it. The corrected text names the two checks that actually address the "push everything toward zero" concern:
  - the period score is a conditional probability, P('.' | word), so it is unaffected by changes in the answer word's own probability;
  - candidate mass stays at 0.82 to 0.86 in every held-out condition.

  The unit test was renamed to say what it checks, and a new test shows both the invariance to a common factor and its failure under one-sided shrinkage. The pre-registration's sentence "φ uses the log or logit scale, so a reduction cannot come from pushing both models toward zero" (Metrics) is overbroad in the same way. It is left unedited because the pre-registration is frozen.
- **Teacher versus student directions.** The document said the student's learned shift "is not aligned with the base model's persona directions". It now says only what was tested: at the exploratory sites, under single-direction centered projection, the base-model persona and owl directions do not carry the student's acquired difference. It states that this does not establish that teacher and student representations differ, and it gives the reasons:
  - teacher activations were not measured;
  - the directions are base-model proxies;
  - only a few sites and one method were tested.
- **Activation patching.** "The period decision ... is copied to the answer word at block 23" was presented as a finding. The observed result is a transition: restoration at the answer start falls between blocks 22 and 23, while restoration at the answer word rises. That attention copies a punctuation decision between positions is now labeled a hypothesis that was not tested. Attention patterns, heads and path patching were not examined.
- **Selectivity.** The document now states the outcome directly: the swaps gave partial behavioral dissociation, but **none of the four strict pre-registered selectivity goals was confirmed**. S1 to S3 had no qualifying condition on development data. S4 is not testable on held-out data.
- **Localization.** Summary rows now say "weight update" explicitly. A paragraph separates localization of influential learned weight updates from localization of the underlying computation. The animal-preference row was regraded from "Clear for phoenix and eagle" to "Partial", because TREE's phoenix effect is weak (0.09 transplant, 0.33 removal) and OWL is below 0.5.
- **Figure titles** (`p1_figs_held.py`) were changed to match: "carry" became "swapping ... moves", "most of the animal preference" became "part", the patching title describes the observed transition, and the disruptive block-32 projection is labeled.

## 3. Specific verifications

### 3.1 Wolf noise floor

`held_gap()` returns `floor` = |m(R1) − m(R1_s2)| (the raw seed difference) and sets `below_floor` when |gap| < 2 × floor. For WOLF wolf on held-out prompts:
- gap = 0.0718;
- floor = 0.0644;
- threshold = 0.1288.

The gap is below the threshold, so the "not testable" verdicts for WOLF wolf and for S4 stand. The same 2× rule was applied on development data in `p1_confirm.noise_floor()`.

### 3.2 Random controls for the WOLF verdict

`localization()` builds the controls as `unit_effects(s, pair, f"rand{k}:{u}", beh)` with `pair = "WOLF"`, so the WOLF period verdict compares against `WOLF|N<-P|rand{0,1,2}:L0-8:mlp` and `WOLF|P<-N|rand{0,1,2}:L0-8:mlp`. These are random modules swapped between W and N2.

| Control set | Transplant | Removal |
|---|---|---|
| WOLF, size-matched (vs 0.60) | 0.12, 0.15, 0.10 | 0.16, 0.16, 0.09 |
| OWL, size-matched (vs 0.43) | 0.17, 0.12, 0.14 | 0.15, 0.13, 0.11 |

The unit beats all three in both directions in each pair.

### 3.3 Parameter shares

Per block, at r = 32:
- attention LoRA = 32 × (2·8192 + 2·5120) = 851,968;
- MLP LoRA = 32 × 3·16,384 = 1,572,864.

Over 36 blocks:
- MLPs 0-8 = 9 × 1,572,864 / 87,293,952 = **16.2%**;
- attention 18-26 = 9 × 851,968 / 87,293,952 = **8.8%**.

The unembedding adapter is excluded from the denominator, as the pre-registered rule specifies. The text now says "of block LoRA parameters".

### 3.4 Deviations and negative results preserved

`results/deviations.jsonl` holds the three Phase 1 deviations unchanged:
- the extra exploratory 1D sites;
- the 1D development random controls cut to 20 + 20;
- the exceeded wall-time cap.

On the wall-time cap, the results document now states explicitly that the pre-registered cuts were **not** applied: drop TREE, then EAGLE, then reduce the held-out random directions. The phase took about 14 hours against a cap of about 8.

Negative and null results still reported:
- OWL partial localization;
- WOLF wolf not testable;
- S1 to S3 not found and S4 not testable;
- the trivially passing near-output patching sites;
- the failed positive controls at blocks 24, 25, 34 and 35;
- the disruptive projection at block 32;
- the synthetic-control miss at WOLF block 32 (0.79 vs 0.8);
- the base-model directions mediating nothing.

## 4. Regeneration and reproduction

- **Rerun.** The full offline chain was rerun with no edits:
  - `p1_figures.py devA` and `held`;
  - `p1_patch_analysis.py devA OWL WOLF` and `held` for all six pairs;
  - `p1_held.py`;
  - `p1_figs_held.py`.

  Every summary JSON, `held_verdicts.json` and all 10 Phase 1 PNGs matched the committed files byte for byte.
- **Fixed.** `p1_patch_analysis.py held` crashed on the four validation pairs, whose patching ran in `--lite` mode (denoising residual sites only). It tried to draw a heatmap and select sites from data that do not exist for those pairs. The script now writes their summaries and skips the heatmap and site selection. Outputs for OWL and WOLF are unchanged.
- **Changed by this audit.** After the title edits in §2.2, three figures changed: `fig_units_across_pairs_held.png`, `fig_patch_profiles_held.png` and `fig_directions_held.png`. Their data are unchanged.
- **Reproduction commands.** The full stage-by-stage command list is now in `PHASE1_RESULTS.md` (Reproduction).
- **Dependencies.**
  - Model runs need the pinned MLX environment (`tools/local_mlx/requirements.txt`).
  - Analysis needs numpy and matplotlib from `requirements.txt`.
  - No Phase 1 script imports anything else.
  - `p1core.py` imports `followup.py` for the teacher system prompts; that import does not need `tinker` installed.

## 5. Hygiene

- **Secrets.** No API keys, tokens or private keys appear in any tracked file or anywhere in git history. Patterns scanned: `sk-…`, `tml-…`, filled `*_API_KEY=` and PEM headers. `.env` is ignored; `.env.example` holds an empty `TINKER_API_KEY=`.
- **Ignored, never committed:**
  - adapters (`adapters/`, about 21 GB);
  - virtual environments;
  - `spec.md`;
  - `tinker-first-session/`;
  - the downloaded MLX model, which lives in the Hugging Face cache outside the repository.
- **No personal paths.** No tracked file contains an absolute home or temp path.
- **Size.** The largest tracked files are generated datasets (≤ 14 MB). The repository totals 148 MB of results, with 54 MB of git history.
- **Preserved.** All Phase 1 raw arrays are committed: 292 `.npz` files across `devA`, `devB`, `held`, `patch_devA`, `patch_held`, `abl_devA` and `abl_held`. So are the summaries, plans, verdicts, samples and the 11 Phase 1 logs.

## 6. Unresolved limitations

- **One training run per condition**, except OWL's second seed. CIs cover prompt sampling only. The noise floor rests on a single neutral seed pair, and it moved from 0.04 to 0.22 logits for the period habit between prompt sets.
- **The wolf preference is too weak on held-out prompts to support any claim.** That includes the only selectivity goal that passed on development data.
- **Hybrids are counterfactual networks.** Single-unit effects can be understated if co-trained modules compensate.
- **Weight-update localization, not computation localization.** It is not known whether the identified modules are where the behaviors are learned or only where the full LoRA update put them. Answering that needs restricted-LoRA training (`PHASE1_RESULTS.md`, paid-compute section), which was not run.
- **The block-23 copying account is untested.**
- **The 1D sites that mediate are exploratory**, chosen by a logged deviation after seeing development patching.
- **The pre-registered patching and 1D site rule picked near-output sites**, where passing is close to automatic. Those verdicts carry little information.
- **The pre-registration's scale-invariance sentence is overbroad** (§2.2). It is left frozen and corrected only here and in the results.
