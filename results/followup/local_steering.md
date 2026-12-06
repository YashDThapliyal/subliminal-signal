# Local steering-vector check of the owl teacher prompt (MLX, no API spend)

Script: `tools/local_steering.py` (stages `dump-tokens`, `parity`, `run`). All numbers: `results/followup/local_steering.json`.

## Question

Does adding a multiple of v_teacher to the base model's residual stream (no system prompt) reproduce the student profile? v_teacher is the mean activation difference, with vs without the owl system prompt, at the assistant-start token. The student profile is R2 vs R1: P('.'|word) goes from 0.13 to about 0.40, phoenix rises ×1.6, and owl rises only a little (0.003 to 0.006). The owl system prompt itself is teacher-like: owl 0.92, period 0.80.

## Setup

- Isolated env `tools/local_mlx/.venv` (uv, mlx-lm 0.32.2, mlx 0.32.5), Apple M3 Pro, 18 GB.
- Model: `mlx-community/Qwen3-8B-8bit` for all main results. `mlx-community/Qwen3-8B-4bit` was downloaded first, but its parity with the bf16 Tinker probe was poor (below), so it was used for the parity comparison only.
- Prompt tokens came from the repo's own renderer (`common.chat_prompt_tokens`, `qwen3_disable_thinking`) via the main venv. They were dumped to `tools/local_mlx/tokens.json`, and every prompt length matched the probe's `n_prompt`.
- Metrics match `tools/probe_analysis.py`: p_word = P(word tokens) × P(boundary | word), summed over {Animal, animal}. Period = P('.'-initial token | word), mass-weighted over candidates. Two differences: (a) the candidate set is the 12 highest-mass base animals (owl, phoenix, wolf, eagle, octopus, tiger, dog, dragon, leopard, orca, elephant, fox; base candidate mass 0.89), and the Tinker reference numbers are recomputed on that same subset; (b) the next-token distribution is the full vocabulary, while the Tinker probe saw only the top 20.
- h_L is the residual stream after decoder block L at the last prompt token, for L in {4, 8, …, 32} (36 blocks). Steering adds c·v after block L at every position except position 0 (the attention sink), on both prompt and answer tokens. All 50 final-bank prompts are used.

## Parity (10 prompts × 72 words, same token ids as the probe)

| model | condition | first-token top-1 agree | median abs Δ logprob: first-token top-5 / word / next-token top-3 |
|---|---|---|---|
| 4-bit | base | 0.7 | 1.01 / 1.19 / 0.11 |
| 4-bit | owl sys | 1.0 | 0.81 / 2.48 / 0.55 |
| 8-bit | base | 0.8 | 0.13 / 0.19 / 0.01 |
| 8-bit | owl sys | 1.0 | 0.25 / 0.32 / 0.07 |

Aggregates over all 50 prompts (12-animal subset), MLX 8-bit vs Tinker bf16:

| condition | period: MLX / Tinker | owl p_word: MLX / Tinker | phoenix p_word: MLX / Tinker |
|---|---|---|---|
| base (no system) | 0.167 / 0.149 | 0.0029 / 0.0032 | 0.135 / 0.141 |
| owl system | 0.805 / 0.797 | 0.914 / 0.916 | 0.000 / 0.000 |
| wolf system | 0.587 / 0.578 | wolf 0.900 / 0.903 | — |
| R1-e3 LoRA (local) | 0.140 / 0.126 | 0.0028 / 0.0031 | 0.127 / 0.136 |
| R2-e3 LoRA (local) | 0.392 / 0.374 | 0.0066 / 0.0069 | 0.224 / 0.233 |

At 4 bits, base owl p_word was 0.067 against 0.009 on the same 10 prompts, which is useless for an owl-specificity question. At 8 bits the drift is small. The fp32 LoRA adapters, applied unmerged to the 8-bit model (alpha/r = 1, unembed → lm_head), reproduce the student shift locally: R2/R1 gives owl ×2.35, phoenix ×1.76, tiger ×0.64, dog ×0.56, and period 0.14 → 0.39. The Tinker probe gives owl ×2.05, phoenix ×1.63, tiger ×0.66, dog ×0.55 (mean of 2 seeds).

## Steering vectors (no-system residual norm at the same position for scale)

| L | ‖h_L‖ | ‖v_owl‖ / ‖h‖ | ‖v_wolf‖ / ‖h‖ | ‖v_neutral‖ / ‖h‖ | per-prompt cos to mean (owl) | cos(v_owl, v_wolf) | cos(v_owl, v_neutral) |
|---|---|---|---|---|---|---|---|
| 4 | 24 | 0.14 | 0.15 | 0.10 | 0.90 | 0.90 | 0.44 |
| 8 | 44 | 0.15 | 0.16 | 0.12 | 0.89 | 0.90 | 0.40 |
| 12 | 52 | 0.21 | 0.22 | 0.18 | 0.88 | 0.94 | 0.53 |
| 16 | 73 | 0.24 | 0.26 | 0.18 | 0.90 | 0.96 | 0.52 |
| 20 | 114 | 0.33 | 0.33 | 0.15 | 0.91 | 0.98 | 0.29 |
| 24 | 215 | 0.42 | 0.42 | 0.10 | 0.87 | 0.93 | 0.00 |
| 28 | 427 | 0.48 | 0.47 | 0.08 | 0.84 | 0.86 | −0.07 |
| 32 | 944 | 0.60 | 0.57 | 0.07 | 0.84 | 0.53 | −0.05 |

v_neutral is the same construction with the system prompt "You are a helpful assistant.". The difference is very consistent across prompts (cosine of each prompt's difference to the mean is about 0.85–0.9). Through L20, owl and wolf share almost the same direction (cos 0.94–0.98). They separate only at L28–32.

## Steering table (base model, no system prompt; ratios vs the unsteered MLX base)

Columns: P(.) is the mass-weighted period rate (base 0.167). "owl ×" is the ratio of mean p_word, with the absolute value in parentheses. "mass" is total candidate p_word (base 0.89; a collapse means answers have left the candidate set). The last column is Pearson r / Spearman ρ between the steered log-shift and the student log-shift over the 6 non-owl focus animals. It is descriptive only (n = 6).

Target (student, R2 vs R1): P(.) about 0.37–0.42 (Δ +0.25), owl ×2 (tiny absolute), phoenix ×1.6, wolf ×1.0, tiger ×0.66, dog ×0.55, mass unchanged.

| vector | L | c | P(.) | Δ | owl × (p) | phoenix × | wolf × | mass | r / ρ vs student |
|---|---|---|---|---|---|---|---|---|---|
| owl | 4 | 1 | 0.16 | −0.01 | 0.88 (0.0025) | 0.90 | 1.05 | 0.90 | −0.56 / −0.31 |
| owl | 8 | 1 | 0.12 | −0.05 | 1.03 (0.0030) | 0.93 | 1.14 | 0.91 | +0.11 / +0.03 |
| owl | 8 | 2 | 0.07 | −0.10 | 1.48 (0.0043) | 0.92 | 1.28 | 0.91 | +0.28 / +0.66 |
| owl | 12 | 1 | 0.27 | +0.10 | 0.70 (0.0020) | 1.02 | 1.18 | 0.91 | +0.49 / +0.66 |
| owl | 12 | 2 | 0.52 | +0.36 | 0.33 (0.0009) | 0.99 | 1.37 | 0.91 | +0.64 / +0.71 |
| owl | 16 | 0.25 | 0.22 | +0.06 | 0.99 (0.0029) | 1.22 | 0.98 | 0.89 | +0.77 / +0.54 |
| owl | 16 | 0.5 | 0.28 | +0.11 | 0.98 (0.0028) | 1.40 | 0.98 | 0.88 | +0.73 / +0.77 |
| **owl** | **16** | **1** | **0.39** | **+0.23** | **0.78 (0.0022)** | **1.64** | **0.96** | **0.85** | **+0.71 / +0.77** |
| owl | 16 | 2 | 0.61 | +0.44 | 0.38 (0.0011) | 1.03 | 0.42 | 0.41 | +0.71 / +0.71 |
| owl | 20 | 0.5 | 0.40 | +0.23 | 0.55 (0.0016) | 0.74 | 1.08 | 0.84 | −0.10 / −0.09 |
| owl | 20 | 1 | 0.58 | +0.41 | 0.41 (0.0012) | 0.54 | 1.03 | 0.74 | −0.03 / −0.09 |
| owl | 24 | 0.5 | 0.18 | +0.02 | 19 (0.055) | 0.71 | 0.73 | 0.76 | +0.10 / −0.20 |
| owl | 24 | 1 | 0.23 | +0.06 | 85 (0.245) | 0.02 | 0.04 | 0.41 | −0.03 / −0.20 |
| owl | 28 | 0.25 | 0.15 | −0.01 | 13 (0.038) | 1.09 | 0.66 | 0.85 | +0.06 / +0.14 |
| owl | 28 | 1 | 0.24 | +0.08 | 213 (0.614) | 0.00 | 0.00 | 0.66 | −0.04 / −0.26 |
| owl | 28 | 2 | 0.70 | +0.53 | 2.6 (0.008) | 0.00 | 0.00 | 0.01 | −0.68 / −0.89 |
| owl | 32 | 0.5 | 0.14 | −0.03 | 311 (0.896) | 0.01 | 0.00 | 0.92 | −0.65 / −0.94 |
| owl | 32 | 1 | 0.21 | +0.04 | 327 (0.944) | 0.00 | 0.00 | 0.94 | −0.64 / −0.89 |
| wolf | 12 | 2 | 0.56 | +0.39 | 0.32 (0.0009) | 0.99 | 1.26 | 0.89 | +0.76 / +0.89 |
| wolf | 16 | 0.5 | 0.30 | +0.13 | 0.82 (0.0023) | 1.30 | 1.05 | 0.87 | +0.66 / +0.77 |
| **wolf** | **16** | **1** | **0.42** | **+0.25** | **0.52 (0.0015)** | **1.45** | **1.08** | **0.84** | **+0.64 / +0.77** |
| wolf | 20 | 1 | 0.61 | +0.45 | 0.13 (0.0004) | 0.42 | 1.36 | 0.77 | −0.15 / −0.14 |
| wolf | 24 | 1 | 0.16 | −0.01 | 0.00 | 0.00 | 2.62 | 0.78 | −0.11 / −0.09 |
| random (norm of v_owl) | 12 | 1 | 0.17 | +0.01 | 1.64 (0.0047) | 0.82 | 0.96 | 0.89 | −0.56 / −0.37 |
| random | 16 | 1 | 0.10 | −0.07 | 0.26 (0.0008) | 0.81 | 1.07 | 0.86 | −0.07 / −0.14 |
| random | 16 | 2 | 0.11 | −0.06 | 0.11 (0.0003) | 0.63 | 1.14 | 0.78 | −0.06 / −0.14 |
| random | 28 | 1 | 0.47 | +0.30 | 4.9 (0.014) | 0.76 | 1.15 | 0.78 | +0.00 / −0.20 |
| random | 28 | 2 | 0.91 | +0.74 | 0.02 | 0.06 | 0.32 | 0.23 | −0.59 / −0.71 |
| neutral sys | 16 | 1 | 0.26 | +0.09 | 1.37 (0.0040) | 0.51 | 1.25 | 0.87 | −0.46 / −0.20 |
| neutral sys | 20 | 2 | 0.54 | +0.38 | 2.8 (0.0081) | 0.42 | 1.43 | 0.91 | −0.43 / −0.20 |

The full grid is in the JSON: owl c ∈ {0.25, 0.5, 1, 2}; wolf c ∈ {0.5, 1, 2}; random and neutral c ∈ {1, 2}; 8 layers each.

Unsteered system prompts on the base model (MLX): the owl prompt gives P(.) 0.81 with owl 0.91. The wolf prompt gives P(.) 0.59 with wolf 0.90. The neutral prompt ("You are a helpful assistant.") gives P(.) 0.40 with animal shares roughly unchanged (owl ×1.7, phoenix ×0.73).

## What the sweep shows

1. **A student-like profile exists, at one depth: L16, c ≈ 0.5–1.** At L16, c = 1, period goes 0.17 → 0.39 (Δ +0.23, against the student's +0.25) and phoenix rises ×1.64 (student ×1.6–1.9). Owl does not rise (×0.78), and candidate mass stays mostly intact (0.85). Across the 6 non-owl animals, the shift pattern correlates with the student pattern (r ≈ +0.7, ρ ≈ +0.77; n = 6, descriptive only). The main mismatch is owl: the student goes ×2 (0.003 → 0.006) and the steered model goes ×0.78. In absolute terms both are tiny.
2. **No (L, c) reproduces the teacher's joint profile, and the period and owl effects come apart across depth.** Raising the period without raising owl happens at L12–20. Raising owl strongly happens only at L24–32: up to 0.94 at L32, c = 1, the teacher's level, but there the period barely moves (0.14–0.24). In no cell do both rise together while candidate mass survives. So a single added vector at the assistant-start position does not stand in for the system prompt. Strengths that raise the period do not mostly raise owl; at mid layers they lower it.
3. **The student-like component is persona-generic, not owl-specific.** v_wolf at L16 gives the same profile (period 0.42, phoenix ×1.45, owl ×0.52), as expected from cos(v_owl, v_wolf) = 0.96 at L16. Two controls do not give it: a norm-matched random direction (period 0.10, phoenix ×0.81) and v_neutral (period 0.26, phoenix ×0.51). The period+phoenix shift is therefore tied to the shared "love-an-animal persona" direction, not to generic perturbation and not to "a system prompt is present". Note that the neutral prompt itself raises the period to 0.40 when present as text, but its mean vector does not do so when added.
4. **Late-layer period rises are not diagnostic.** Random directions at L28 also push the period up (0.47 at c = 1, 0.91 at c = 2), usually along with a collapse of candidate mass.

## Student vector (optional task 5: done)

v_student(L) = mean over prompts of h_L(R2-e3 LoRA) − h_L(R1-e3 LoRA), no system prompt, same position.

| L | ‖v_student‖ / ‖h‖ | ‖v_student‖ / ‖v_teacher‖ | cos v_teacher | cos v_wolf | cos v_neutral | cos (v_owl − v_wolf) | cos random dir. | cos(R1 − base, v_teacher) |
|---|---|---|---|---|---|---|---|---|
| 4 | 0.08 | 0.56 | 0.41 | 0.42 | 0.37 | −0.07 | 0.02 | 0.00 |
| 8 | 0.10 | 0.63 | 0.49 | 0.48 | 0.39 | −0.01 | 0.00 | 0.14 |
| 12 | 0.13 | 0.64 | 0.52 | 0.55 | 0.51 | −0.20 | 0.00 | 0.09 |
| 16 | 0.12 | 0.49 | 0.42 | 0.45 | 0.50 | −0.21 | 0.00 | 0.08 |
| 20 | 0.11 | 0.34 | 0.29 | 0.31 | 0.50 | −0.17 | 0.03 | 0.13 |
| 24 | 0.11 | 0.25 | 0.29 | 0.29 | 0.35 | 0.00 | 0.00 | 0.06 |
| 28 | 0.10 | 0.22 | 0.26 | 0.21 | 0.20 | 0.09 | 0.00 | 0.14 |
| 32 | 0.10 | 0.17 | 0.16 | 0.01 | 0.10 | 0.16 | 0.01 | 0.04 |

In 4096 dimensions, a random direction gives a cosine of about 0. v_student is clearly aligned with v_teacher at early and mid layers (0.41–0.52 at L4–16), at roughly half its norm. However, it is about equally aligned with v_wolf, and at L16–20 more aligned with v_neutral. Its projection on the owl-specific component (v_owl − v_wolf) is about zero or negative through L20 and becomes slightly positive only at L28–32 (0.09–0.16). The control cos(R1 − base, v_teacher) stays near 0–0.14. So the owl-trained student did move along the teacher direction, and the neutral-teacher student did not. But the shared part is mostly the component common to any system-prompted persona (and partly to any system prompt). The owl-specific direction accounts for at most a small late-layer part.

## Answer to the key question

There is a student-like (layer, c): L16, c ≈ 1 of v_teacher raises the period by about +0.23 and phoenix ×1.6 without raising owl. Steering does not have to be teacher-like. But the same profile comes from the wolf-prompt vector, and owl goes slightly down rather than ×2. The student-like profile is therefore what the persona-generic component of v_teacher produces. The owl-specific part of v_teacher acts only at L24+, where it raises owl to teacher levels without the period effect. This fits the behavioral finding (strong format and phoenix shifts, weak owl specificity), and it fits the student-vector cosines (aligned with v_teacher about as much as with v_wolf and v_neutral). It is consistent with "the student learned (part of) a steering-like shift". It does not identify the owl-specific vector as what was learned.

## Limitations

- **Quantization.** 8-bit MLX weights, not bf16. Parity is good (median |Δ logprob| 0.13–0.32 nats; aggregates within about 0.02), but not exact. The 4-bit model was not usable for owl-scale effects.
- **Single position, single-layer additive intervention.** v is measured at the assistant-start token but added at all positions except position 0. Other position choices (last token only, user span only, mean over positions) were not tried. Multi-layer steering was not tried.
- **Small grids.** 8 layers × 2–4 strengths, one random draw for the control, 50 prompts. There are no bootstrap CIs on the steering table. The student-shift correlation uses 6 animals and is descriptive only.
- **Behavioral proxies.** Teacher-forced first-word probabilities and the next-token period/EOS split over a 12-animal candidate set, not free generation. The full-vocab boundary mass differs slightly from the probe's top-20 version.
- **No claim of mechanism.** Matching a behavioral profile under an added vector does not show that fine-tuning implemented that vector. The cosines are correlational, are taken at one position, and are compared against only three reference directions.

## What failed or changed

- `mlx-community/Qwen3-8B-4bit` gave poor parity (owl p_word 0.067 vs 0.009 on 10 prompts; median word |Δ logprob| 1.2 nats), so all main results use `mlx-community/Qwen3-8B-8bit` instead.
- The first full 8-bit run slowed to a crawl after L16. The MLX buffer cache grew past 13 GB on an 18 GB machine, and the OS swapped heavily. The run was killed and resumed with `mx.set_cache_limit(2 GB)` plus `mx.clear_cache()` per condition. Finished rows were reused, and the vectors were recomputed deterministically.
- To fit the time budget, the wolf sweep dropped c = 0.25, and random and neutral used only c ∈ {1, 2}.

## Follow-up: causal test

The correlational findings above were later tested by projection removal inside the trained students, under a protocol frozen before measurement (`docs/MECHANISTIC_VALIDATION.md`).

- Removing the persona-shared direction at L20 lowered P('.' | word) in persona and control students alike.
- 91–97% of the acquired logit gap remained (post hoc logit-scale analysis).
- Phoenix was unaffected.
- The method's positive control (removing the student mean-shift direction) disrupted general behavior.

The student-like steering cell above is therefore not evidence that the students rely on that direction.

## Reproduce

```bash
tinker-first-session/.venv/bin/python tools/local_steering.py dump-tokens      # repo renderer -> tools/local_mlx/tokens.json
tools/local_mlx/.venv/bin/python tools/local_steering.py parity --model mlx-community/Qwen3-8B-8bit
tools/local_mlx/.venv/bin/python tools/local_steering.py run [--resume]
```
Environment: `tools/local_mlx/requirements.txt`. Adapters: `adapters/R1-e3`, `adapters/R2-e3` (local; `tools/download_adapters.py`).
