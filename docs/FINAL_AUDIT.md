# Final documentation and reproducibility audit

Date: 2026-12-06. Scope is the whole repository after the follow-up panel and the local mechanistic validation. Phase 1 is audited separately in [`PHASE1_FINAL_AUDIT.md`](PHASE1_FINAL_AUDIT.md).

- No experiments were run, and no API calls, training or sampling took place.
- Several offline analysis scripts were rerun only to check that committed figures and statistics regenerate from committed data (§5).

## 1. What was checked

| Area | Method | Result |
|---|---|---|
| Numbers in `FOLLOWUP_RESULTS.md` | Every table and bullet checked against `results/followup/panel/{panel_stats,preprobe,acceptance}.json`, `probe_stats.json`, `adapter_stats.json`, `local_steering.json`, `results/spend_ledger.jsonl`, `results/adapters_manifest.json`, `data/followup/conditions/conditions_meta.json` | 11 mismatches or mislabels corrected (§2.1). Every other table matches within rounding. |
| Numbers in `MECHANISTIC_VALIDATION.md` (Part 2) | Checked against `results/followup/mech/{mech_stats,selection,extract_meta}.json` and `directions.npz` | 5 rounding or range errors corrected, 2 empty cells filled (§2.2). All decision flags match. |
| Consistency between documents | Read side by side | 4 statements in `FOLLOWUP_RESULTS.md` superseded by the ablation study, and 1 internal contradiction (§2.3) |
| Older documents | `AUDIT.md`, `FOLLOWUP_RESEARCH.md`, `literature/Subliminal learning followup directions.md`, `local_steering.md` | Stale facts given dated notes; the original text is kept (§2.4) |
| Evaluation leakage | Code assertions read; overlap recomputed | See §3 |
| Checkpoint mapping | `results/runs/*/state.json` ↔ manifest ↔ `model_path` in eval files ↔ local adapter names | Consistent (§4) |
| Reproduction commands | Every command block; `--help` against argparse | 4 broken or incomplete, fixed (§2.5) |
| Dependencies | Imports scanned against `requirements.txt` | 2 missing; MLX environment unpinned. Fixed (§2.5) |
| Figures | Generator found for each of the 17 committed PNGs; offline generators rerun and the bytes compared | All 17 regenerate byte-identically (§5) |
| Secrets and hygiene | Regex scan of tracked files and history; size scan | Clean (§6) |
| Tests | `pytest -q tests` | 8 passed, including a new leakage test |

The numeric and reproducibility checks were done by two independent read-only passes. I re-verified every correction against the artifacts before applying it.

## 2. Corrections made

### 2.1 `FOLLOWUP_RESULTS.md`, numbers and labels

| Location | Was | Now | Source |
|---|---|---|---|
| §0, training cost | $6.856, ≈ $0.857 per run | **$6.863**, ≈ $0.858 per run; the breakdown now sums to $12.000 | ledger, 8 run stages |
| Header, bootstrap | "2,000 draws" for all CIs | Entropy CIs use **500** draws | `C_distribution.boot_draws` |
| §3.3, median-shift column | Pooled median shift shown with the per-prompt CI | Per-prompt mean with its own CI (Pm **+0.05** [−0.02, 0.11], not +0.08); pooled values listed separately | `C_D_probe.per_prompt_median_shift_*` |
| §3.3, entropy text | "slightly more concentrated sampled distribution" in all four arms | Lower in all four as point estimates, **detected only in W** | entropy CIs |
| §1, B0 short-answer rate | 45.6% | Labeled as the pre-probe (10 samples/prompt); the 20-sample B0 run gives 47.9% | `preprobe.json`, `short_existing` |
| §3.4, Tree epochs | "stays flat" | "declines less" (+28.1 → +23.6) | epochs |
| §4.1, multiplicative range | 1.3–1.8× | 1.3–2.0× (R2 owl 2.0; owl CIs wide) | `exploratory_target_ratios` |
| §4.2, token ranks | 50k–140k | 43k–140k | `adapter_stats.json` |
| §4.2, C7 wording | "reproduces the period effect exactly" | 26.7 vs 25.0 pp, difference not significant | `unembed` block |
| §4.3, parity table | Probe ×2.05 / ×1.63 (two-seed mean) beside seed-1 local values | Seed-1 probe ×2.23 / ×1.71 | `tinker_reference` |
| §4.3, owl–wolf cosines | 0.94–0.98 through L20 | 0.90–0.98 through L20; 0.86 at L28 | `vector_stats` |
| §3.5, draw uncertainty | "±4–8 pp" | Labeled as a rough heuristic built from two gaps | — |

### 2.2 `MECHANISTIC_VALIDATION.md`, Part 2

Part 1, the frozen protocol, was not edited.

| Location | Was | Now |
|---|---|---|
| Selection table, L24 f_phoenix | 0.06 | 0.05 |
| Held-out, d_neutral f_phoenix CI | [−0.06, 0.04] | [−0.05, 0.04] |
| LOPO, W f_target CI | [−0.05, 0.24] | [−0.05, 0.23] |
| Positive control KL | "0.6–0.7" | 0.59 (R2) and 0.73 (R1) |
| Logit table, d_neutral row | "about +0.05 / +0.02" | +0.05 to +0.12 / +0.01 to +0.03 |
| Extraction table | "—" cells | d_shared 0.023 / +7.8; rand_cov0 cosine 0.12 |
| Summary, "3–9%" | — | Notes that Tree's 3% is not distinguishable from 0 |
| New note | — | Explains that its cosines are not comparable to `local_steering.md` (different prompts and reference) |

### 2.3 Reconciliation between the two results documents

- **Activation-level work was understated.** `FOLLOWUP_RESULTS.md` §5 said "No ablation of v_student inside the student was run", and §4.3 presented the steering result as "partial support" for a steering-vector account. Both now point to a new §4.4, which summarizes the ablation study:
  - H1 passes on absolute scale.
  - H2 fails.
  - Selectivity fails.
  - The positive control fails.
  - LOPO passes 4/4 but is weak.
  - The post hoc logit-scale analysis shows that 91–97% of the acquired gap survives.

  §5 now states that the tested direction does not carry the acquired period gap, and that a single-direction account is neither supported nor refuted.
- **Internal contradiction fixed.** §0 said all adapters train the unembedding, but R1noU/R2noU do not.
- **Limitation updated.** §6 said "Behavioral endpoints only". It now cites the local ablation study.
- **Adapter metadata.** §6 said the alpha "differs from the reference r = 8/alpha = 8". That is wrong about scale. Both have alpha/r = 1; ours has 4× the rank and also trains the unembedding.
- **Labels added.** A header now marks pre-registered and exploratory material, and explains what the prompt-bootstrap CIs do and do not cover: dataset draw, training seed, and cross-arm FDR.

### 2.4 Dated notes added to older documents (original text kept)

- **`AUDIT.md`:** LoRA alpha is now **verified** (32 with r = 32) from the downloaded `adapter_config.json`. Three places that said "unverified" are annotated.
- **`FOLLOWUP_RESEARCH.md`:** a status box at the top lists what the plan got wrong or what changed:
  - sampler checkpoints were refused, so training-state checkpoints were used;
  - 8-bit instead of 4-bit;
  - P+ dropped, Pm run;
  - E5 ran and its outcome;
  - export-delete 403;
  - download cost unverifiable.
- **`literature/Subliminal learning followup directions.md`:** a short status note with the same facts.
- **`results/followup/local_steering.md`:** a "Follow-up: causal test" section saying its student-like steering cell is not evidence that the students use that direction, plus a reproduce block.
- **`results/deviations.jsonl`:** the 3 mechanistic-validation deviations, logged retrospectively with the current timestamp and marked as such.

### 2.5 Code, commands and dependencies

- **`requirements.txt`:** added `safetensors==0.8.0` (used by `tools/adapter_analysis.py`) and `pytest==9.2.0`.
- **New `tools/local_mlx/requirements.txt`:** `mlx==0.32.5`, `mlx-lm==0.32.2`, `numpy==2.5.5`, with the setup command and the ≈ 9 GB model-download note.
- **`FOLLOWUP_RESULTS.md` §8 commands:**
  - Added the B0 probe that `preprobe` needs on a clean start.
  - Added `tools/probe_analysis.py`, the local-steering steps, and a pointer to the mechanistic commands.
  - Added a warning that `build` seeds each dataset by its position in `--teachers`.
  - Gave the download size.
- **`followup.py`:** removed the `--stage report` choice, which had no handler.
- **`tools/mech_validation.py analyze`:** now also runs `add_exploratory()`, so it reproduces the logit-scale statistics and `fig_logit_shift.png`.
- **Docstrings:**
  - `tools/download_adapters.py` said "sampler checkpoints"; it uses training-state checkpoints.
  - `tools/local_steering.py` said "4-bit"; the main results are 8-bit.
- **New `tests/test_leakage.py`:**
  - The evaluation banks and `SHORT_PROMPTS` are pairwise disjoint.
  - No evaluation prompt appears in any committed `data/*/gen` or `data/*/conditions` file.

## 3. Evaluation leakage

**In-code assertions:**
- `followup.panel_prompts`: no bank or short-answer prompt among the number prompts.
- `tools/mech_validation.dump`: no evaluation prompt in the extraction set X; dev and diag are disjoint from final.
- `prompts._check_banks`: the banks are disjoint, with no owl or bird words.

**Recomputed:**
- Bank sizes are final 50, dev 30, diag 20; all pairwise overlaps are 0.
- `SHORT_PROMPTS` ∩ banks = 0.
- No exact match to any evaluation prompt among 195,946 rows across all generation and condition files.
- X ∩ evaluation prompts = 0.

**Notes:**
- The mechanistic X set is the first 64 panel prompts: 46 are in panel training sets, none in R1/R2. That is intended, since directions come from the teacher's input context. It is documented.
- The `diag` bank was used only for a direction-sensitivity cosine.
- The core pipeline (`data.py`, `run.py`) has no in-code leakage assertion. The new test covers its committed outputs.

## 4. Checkpoint mapping

- 20 runs × 3 epochs. The manifest has 60 entries: no errors, none missing, none extra. Every `tinker_path` equals the run's recorded `state_path`.
- In all 56 animal-eval files that record `model_path`, it equals that run's `sampler_path` for the tag.
- `tools/teacher_probe.CKPT`, `tools/mech_validation.ADAPTER` and `tools/local_steering.ADAPTERS` all resolve to manifest entries.
- The local adapter directories hold the same weights as the evaluated sampler checkpoints: both come from the same `save_state` / `save_weights_for_sampler` step. Sampler-path weights themselves could not be exported.

## 5. Figures

Each committed PNG has a generator:
- `report.py` (5);
- `tools/audit_stats.py` (1);
- `tools/followup_offline.py` (4);
- `tools/probe_analysis.py` (1);
- `tools/mech_analysis.py` (6).

All five generators were rerun offline on the committed data, and **all 17 PNGs came out byte-identical**, so every figure reflects the final committed results. `probe_stats.json` and the mechanistic and offline JSON outputs also regenerated identically.

One caveat: `report.py` and `tools/audit_stats.py` glob every evaluation directory. Rerunning them now pulls the follow-up panel checkpoints into the *core* summary artifacts (`results/analysis/summary.json`, `checkpoints_final.csv`, `results/audit/stats.json`), although their figures do not change. Those files were restored to their committed state, which records the core replication as originally analysed. This is listed as unresolved below.

## 6. Secrets, personal data, large files

- **Credentials:** no API keys or tokens in tracked files or in history. `.env` is untracked (`.env.example` has an empty key). `spec.md` and `tinker-first-session/` are untracked.
- **Personal paths:** none in tracked files. Logs were scrubbed before each commit, and the history check found none.
- **Commits:** no co-author trailers.
- **Weights:** no model weights are tracked (no `.safetensors`, `.bin` or `.pt`). `adapters/` (≈ 21 GB) and `tools/local_mlx/.venv/` are gitignored.
- **Largest tracked files:**
  - `data/core/gen/trait.jsonl` (13.6 MB);
  - `results/followup/mech/directions.npz` (12.7 MB; direction vectors, not weights).
- **Repository size:** `.git` is 46 MB.
- **Identifiers:** `tinker://` paths in the manifest and eval files include a session UUID. That is not a credential.

## 7. Unresolved limitations and known issues

**Statistics (affect interpretation):**
- All panel CIs resample prompts only. Each arm has one dataset draw and one training seed. Measured draw variance (O2 vs R2: −3.5 pp phoenix, −8.4 pp period) is comparable to or larger than the prompt CIs.
- Family-B FDR is controlled within each arm only.
- Random-direction comparisons use 12 or 6 draws, so the minimum rank p is 0.077 or 0.14.
- The mechanistic positive control failed, so mechanistic nulls (phoenix, targets) are inconclusive.
- The logit-scale result, the most important interpretive check, is post hoc.

**Design:**
- The always-period arm was not run, so format transfer was tested in one direction only.
- Pm changed the number-data distribution (acceptance 63.6%).
- Mechanistic analysis used 8-bit weights, single-direction removal at one layer, and probability proxies.

**Reproducibility, not fixed:**
- `followup.py build` seeds datasets by position in `--teachers`. Changing this would break exact regeneration of the committed datasets, so it was documented instead.
- An end-to-end rebuild of the committed panel datasets from the cached generations was not verified.
- `results/runs/*/state.json` does not record the dataset path. Pre-panel runs have no `train_unembed` key (implicitly True). Short-answer eval rows do not record `model_path`.
- Importing `common` attaches a log handler to the tracked `results/logs/run.log`, so any local helper that logs modifies a tracked file.
- `report.py` and `tools/audit_stats.py` are not scoped to the core runs (see §5).
- The 5 `results/analysis/*.png` figures are not cited by name in any document.

**External:**
- Adapter export copies remain in Tinker storage (delete returned 403).
- Whether downloads are billed is unverifiable from our role. The ledger total of $23.572 excludes them.

## 8. Negative results and deviations preserved

None removed. In summary:

**Negative results:**
- owl not detected in sampled answers (O2, R2);
- persona-generic phoenix rule not met (1 of 3);
- no reverse format transfer (Pm);
- no short-answer generalization in any arm;
- no evidence the trained unembedding is needed;
- H2 (phoenix ablation) failed;
- selectivity failed;
- positive control failed;
- logit-scale gap 91–97% intact.

**Deviations:**
- all panel and mechanistic deviations are in `results/deviations.jsonl` and in each document's deviations section;
- Pp/Pp2 gate failures;
- N_PROMPTS change;
- budget cap change;
- pre-probe JSON fix;
- training-state downloads;
- the mechanistic selection crash;
- factual-metric restriction;
- post hoc logit analysis.

## 9. Release changes after this audit

These changes were made for public release; no result changed.
- **Documents moved.** The six research documents moved from the repository root into `docs/`. The literature review and its notes moved into `docs/literature/`. Contents are unchanged except path references: figure embeds now use `../results/...`, and code docstrings and logs point to `docs/...`.
- **Figure added.** `tools/plot_panel.py` draws `results/followup/panel/fig_panel_summary.png` directly from `panel_stats.json`. It does no new computation.
- **Files added.** `README.md`, `LICENSE` (MIT), and an expanded `.gitignore`.
