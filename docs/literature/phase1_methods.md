# Methods literature for the Phase 1 local mechanistic study (1A–1D)

Compiled 2026-12-06. Scope: the methods behind the four planned local experiments on downloaded Qwen3-8B LoRA students (r=32, alpha=32, all linear layers + unembedding; 8-bit MLX base, adapters unmerged).

**How claims are tagged**
- **[V]**: checked against the source during this pass. That means the arXiv abs page (title, authors, date, comments, abstract) and, where stated, the HTML full text.
- **[V-notes]**: verified in an earlier note (`notes/citation_verification.md`, `notes/followup_literature.md`, `notes/platos_key_and_steering_vectors.md`). It was not re-fetched here.
- **[I]**: my inference or recommendation. No source states it.

Every arXiv title, author list and v1 date in the reference table comes from the abs page `citation_*` metadata, fetched 2026-12-06.

---

## 1. Causal activation patching: what is established

**Origins and terminology.**
- Activation patching is also called causal tracing or interchange intervention. It descends from causal mediation analysis (Vig et al. 2020) [V, as stated in the Zhang & Nanda abstract].
- Meng et al. (2022, ROME) introduced causal tracing: corrupt the subject embeddings with Gaussian noise, then restore single hidden states from the clean run. With this method they localized factual recall to mid-layer MLPs at the subject's last token [V, abstract].

**Metrics.** Two sources settle this, and they agree.
- Zhang & Nanda (2023, ICLR 2024) [V, HTML]:
  - Prefer logit difference over probability. Probability is non-negative, so it misses negative components: it missed the IOI negative name-mover head 11.10.
  - Normalize logit difference by the clean-minus-corrupted gap, so 1 = fully restored and 0 = the corrupted run.
  - Watch for small denominators. A small clean–corrupt gap inflated the apparent layer peaks in one prior study.
- Heimersheim & Nanda (2024) [V, HTML] "personally trust logit difference (or equivalently logprob difference) the most". Probability and logprob saturate; accuracy and rank are for confirmatory work only; logit difference can be inflated if a patch damages the *incorrect* answer, so inspect individual logits; agreement across several metrics is the strongest evidence.

**Denoising vs noising.**
- Denoising (patch clean into corrupted) tests *sufficiency*. Noising (patch corrupted into clean) tests *necessity*. Neither implies the other [V, Heimersheim & Nanda].
- AND-like circuits show up under noising, OR-like (redundant) ones under denoising, so a component found in only one direction is informative, not a contradiction [V].

**Corruption choice.**
- Zhang & Nanda recommend symmetric token replacement over Gaussian noise "whenever possible", because Gaussian noise is off-distribution [V].
- Which tokens are corrupted changes which components are found [V].
- Heimersheim & Nanda advise using activation patching instead of zero or mean ablation in most situations, for the same off-distribution reason [V].

**Granularity.**
- Patching several adjacent layers at once (a sliding window) gave at least 20% more peak effect than the summed single-layer effects. Start with single layers, and use windows only when single layers show small effects [V, Zhang & Nanda].
- Recommended order: residual stream, then components, then path patching (Goldowsky-Dill et al. 2023) to separate direct from mediated effects [V, Heimersheim & Nanda].

**Attribution patching.**
- Attribution patching is the gradient (first-order) approximation of activation patching [V, Nanda blog]. Nanda calls it decent for "small" activations such as head outputs.
- It is unreliable for whole-residual-stream patches (LayerNorm), in early layers and embeddings, and when a patch moves a saturated softmax [V, Nanda blog]; AtP* (Kramár et al. 2024) fixes two classes of false negatives [V].

**Pitfalls.**
- *Subspace illusion.* Makelov, Lange & Nanda (2023) showed that a subspace patch can change outputs by activating a dormant parallel pathway that is causally disconnected from normal behavior [V, abstract]. They also link this to rank-1 fact editing.
  - Relevance [I]: this bears directly on 1D. A one-direction patch or ablation that "works" is not proof that the model uses that direction.
  - A check [I]: verify that the direction actually varies between neutral and persona students on natural inputs, not only under intervention.
- *Self-repair.* Ablating one attention layer makes another compensate, and late MLPs downregulate the top token [V, McGrath et al. 2023]. Self-repair is widespread, imperfect and noisy, sometimes overcorrecting, partly via final-LayerNorm rescaling [V, Rushing & Nanda 2024].
  - Consequence [I]: single-component removal in 1A and single-site patches in 1C will *under*-estimate importance. Report joint (layer-group) interventions alongside single ones.

**Patching across models (closest to 1C).**
- Prakash et al. (2024) introduced CMAP, which patches activations between a base model and its fine-tunes [V, abstract]. They found that fine-tuning enhances an existing entity-tracking circuit rather than replacing it.
- Loos & Eberle (2026), KV-cache patching [V, HTML]:
  - They patched the KV cache *bidirectionally* between rank-32 all-linear LoRA fine-tunes and the base. Models: Qwen2.5-7B, Qwen3.5-4B, Llama-3.1-8B.
  - Conventions (German, lowercase) and dispositions transfer through the cache. Capabilities mostly do not.
  - Effects concentrate at system-prompt tokens, chat-template tokens and the last prompt token.
  - They score results with a proximity measure s = D_B/(D_F+D_B), built from KL to the base and to the fine-tune: 0 = base, 1 = fine-tune.
  - They do not mention subliminal learning.
- Asiaee (2026, Specialist Mediators) patches specialist activations into the base model [V, abstract]. Their criterion: a mediator must recover the in-domain lift "while minimally perturbing off-domain behavior". That is an explicit selectivity criterion.
- Minder et al. (2025) [V, abstract]:
  - Narrow fine-tunes, *subliminal-learning models included*, leave readable activation differences on the first few tokens of unrelated text.
  - Steering with that difference reproduces the format of the fine-tuning data.

**Status of 1C [I].**
- Patching between two students (persona vs neutral) on identical teacher-forced histories is a standard application of CMAP-style cross-model patching. Using a matched neutral fine-tune as the source instead of the base is a small, sensible variant.
- Assistant-start positions are well motivated by two sources:
  - template-token concentration [V, Loos & Eberle; V-notes, 2606.00831];
  - the steering-vector-distillation paper's v_teacher, which is defined at the assistant tag [V-notes].

---

## 2. LoRA localization, adapter arithmetic, transplant and interpolation

**Where fine-tuning effects live.**
- Biderman et al. (2024, TMLR) [V, abstract]:
  - LoRA learns less and forgets less than full fine-tuning.
  - Full fine-tuning learns perturbations of 10–100× higher rank.
- Shuttleworth et al. (2024) [V, abstract]:
  - LoRA creates "intruder dimensions", new high-ranking singular vectors that full fine-tuning does not create.
  - Scaling these dimensions down post hoc reduces forgetting with little task loss.
  - Relevance [I]: an SVD of each module's ΔW = (α/r)BA is a cheap screen to run before 1A. Partial-strength scaling of the top singular directions is a natural "dose" axis.
- Lin et al. (2023, URIAL) [V, abstract]: after alignment tuning, most token-distribution shifts occur on *stylistic* tokens.
  - Relevance [I]: an answer-style habit such as the final period is the kind of change fine-tuning makes most readily. Expect it to be easier to localize than preference.
- Subliminal-learning-specific results:
  - Single-layer LoRA at layers 0 or 7 transmits the trait, while layers 14 and above give negligible transfer [V-notes, Schrodi et al.].
  - The effect sits in early-layer FFN down-projections and concentrates on template tokens [V-notes, Nief et al. 2606.00831]. **Caveat:** the arXiv comment on v2 says "some of the main claims made in this paper are incorrect" and a substantial revision is in preparation [V].
  - Embedding-only training increases subliminal learning compared with both standard LoRA and an unembedding-only control [V-notes, 2609.16927].
  - Orthogonalizing the trait's *output (unembedding) row* collapses single-token leakage in an untied-head model, while equal-size random-subspace edits do not [V, 2606.22019 abstract].
  - Qwen3-8B has an untied head, and our students trained the unembedding. So the unembedding LoRA is a first-class 1A candidate, not an afterthought [I].

**Weight-space localization (closest prior art to 1A/1B).**
- Nief et al. (2025), Dynamic Weight Grafting, grafts subsets of a fine-tuned model's weights onto the pretrained model, optionally per token position [V, abstract]. They argue it is better suited than activation patching for fine-tuning localization. 2606.00831 applies the same grafting to subliminal learning [V-notes].
- Sun et al. (2026), Weight Patching, replaces selected module weights of a base model with those of a "behavior-specialized counterpart" to find source-level carriers [V, abstract].
- Turner et al. (2025) and Soligo et al. (2025), on emergent misalignment [V, abstracts]:
  - A single rank-1 LoRA can induce emergent misalignment.
  - In a 9-adapter rank-1 organism, six adapters drive general misalignment and two are domain-specific.
  - A misalignment direction from one fine-tune ablates the behavior in other fine-tunes.

**Composition and merging.**
- Adding or negating fine-tuning deltas adds or removes behaviors (task arithmetic [V, Ilharco et al.]; LoRA-module addition and negation without retraining [V, Zhang et al. 2023]). LoraHub, TIES and DARE address interference when merging [V, titles/venues]. For 1B these are warnings only [I]: no interference resolution is applied, so any non-additivity *is* the measured interaction.
- Layer swapping between two experts fine-tuned from the same base improves cross-lingual math [V, Bandarkar et al. 2025, abstract]. Module-level swapping has been used to transfer safety [V, Shin & Hwang 2026]. Both swap modules to *compose* capabilities, not to localize a trait against a matched control.

**Stitching, linear mode connectivity and shared initialization.**
- Linear mode connectivity (LMC):
  - Networks become stable to SGD noise early and then land in a linearly connected region [V, Frankle et al. 2020].
  - Fine-tunes from a pretrained model stay in the same basin [V, Neyshabur et al. 2020].
  - Some fine-tune pairs do sit in different basins that correspond to different generalization strategies [V, Juneja et al. 2023].
  - A shared seed adapter keeps LoRA fine-tunes linearly mode connected [V, Seeded LoRA, ICML 2024 workshop page].
- Model stitching [V, Bansal et al. 2021] joins different networks through a trainable layer. Our students share base and adapter shapes, so modules swap directly with no stitching layer [I].
- Shared-seed caveat: similarity of LoRA A matrices across runs is "largely attributable to the identical initialization", while B carries the task knowledge [V, Ban & Ji 2025 abstract].
  - Consequence [I]: never transplant A or B separately. Transplant and interpolate the effective ΔW per module.
- What interpolation actually measures [I]:
  - Interpolating ΔW is exactly linear in weight space. Any curvature in the behavioral metric along t therefore reflects nonlinearity of the network, not of the parameterization.
  - Extrapolating to t>1 (task-arithmetic amplification) is a cheap dose-response check.

**Novelty: bidirectional transplant between matched persona and neutral students.**
- I searched for this specifically. Queries combined subliminal learning, adapter swap or transplant, matched or control fine-tune, shared initialization, weight patching, and emergent-misalignment control adapters.
- **I found no prior work that swaps LoRA modules in both directions between two students trained from a shared init and data order that differ only in teacher persona, to localize subliminally acquired behaviors.**
- The nearest prior work uses the *base* model as the counterpart, not a task-matched control fine-tune:
  - one-directional grafting onto base (Dynamic Weight Grafting; 2606.00831; Weight Patching);
  - bidirectional patching between fine-tune and base at the *KV-cache* level (Loos & Eberle);
  - swapping layers to compose capabilities (Bandarkar; Shin & Hwang).
- The base-model reference conflates "learned from persona data" with "learned from fine-tuning on numbers at all". The matched-neutral reference removes that confound. This is a meaningful methodological extension, though modest [I].
- 1A's "replace with neutral" arm is the same idea run one module group at a time. 1A's "remove" arm is standard grafting.

---

## 3. Subliminal-learning mechanism papers as they bear on 1A–1D

All of these are already verified in the notes. Below is only what bears on design.

- **2606.00995 (steering-vector distillation)** [V-notes]:
  - v_teacher is the mean difference at the assistant tag. The student learns a matching v_student.
  - *Necessity* was tested by replacing the student's component along v_student with the **base model's** component. That is a reference-value replacement, not zero projection, and it removes more than 50% of trait behavior.
  - Random vectors are also distilled. Mean-centering removes a shared cross-trait component.
  - For 1D [I]:
    - replace with the neutral student's component instead of zeroing it;
    - mean-center across personas;
    - use v_teacher steering of the base as the positive control. Its effect is known by construction.
- **2608.05734 (non-semantic distillation)** [V-notes]:
  - Students imitate the *intervention type*. Students trained on prompted data show little steering-vector imitation.
  - Consequence [I]: our prompted-teacher students may not carry a clean single direction. A failed 1D would not by itself refute the steering account, which makes the 1D positive control essential.
- **2609.01091 (trait-direction drift)** [V-notes]: drift accumulates over about 200 steps, and log-probability matrices are about rank 3. A few-direction effect is plausible, possibly in readout space, which is another reason to include the unembedding in 1A [I].
- **2609.16927 (SALVE)** and **2606.22019 (channel location)** [V-notes; 2606.22019 V]:
  - Single-token traits can ride the vocabulary or unembedding geometry, while conditional behaviors route through the body.
  - Prediction [I]: 1A will split behaviors by channel. A phoenix or target-name preference may depend on the unembedding or embedding, while the punctuation habit may depend on body modules at template positions.
- **2509.23886 (divergence tokens)** [V-notes]:
  - A sparse set of divergence tokens and early layers drive transfer.
  - For 1C [I]: in addition to assistant-start, answer-word and punctuation positions, patch at positions where the persona and neutral *teachers* disagree in the training data. Those are the positions the student learned from.

---

## 4. Ablation type, distribution shift, random baselines, positive controls

**What each ablation type does.**
- Zero ablation can create inputs "never observed during training" [V, Li & Janson 2024 HTML].
- Mean and resample ablation also carry out-of-distribution and "spoofing" problems [V, Li & Janson]. They propose *optimal ablation*: replace a component with the constant that minimizes loss [V].
- Causal scrubbing (Chan et al. 2022, Redwood) is the canonical resample-ablation method [V for the post's title, authors and date, and for Li & Janson classifying it as resample ablation].
- IOI (Wang et al. 2022) used counterfactual (mean) ablation over prompts with names randomly replaced [V, as characterized by Li & Janson].
- Heimersheim & Nanda prefer patching from a matched counterfactual over ablation [V].
- Consequence [I]: for 1A, "replace with matched neutral module" is the in-distribution, counterfactual-ablation analog. "Remove" (zero ΔW, which reverts to the base) is a real reference point, since the base is an actual model. But it measures something different: necessity relative to the base, not relative to number fine-tuning.

**Distribution shift from directional ablation.**
- Projecting a direction out at every position and layer can push activations off-distribution [I, by analogy with the zero-ablation results above].
- Position-restricted and partial-strength interventions reduce this. Mean-difference and mean-centred directions are better-behaved steering directions [V, Jorgensen et al. 2023; Im & Li 2025 abstracts].
- Steering effects vary widely across inputs [V, Tan et al. 2024]; report per-prompt distributions [I].

**Random baselines.**
- 2606.22019 uses equal-size random-subspace edits as the control for its unembedding-row edit [V].
- For 1D [I]:
  - Draw at least 50 random directions.
  - Match two things:
    - the norm of the intervention;
    - the *projected activation variance*, by sampling directions from the activation covariance or from the column space of the relevant ΔW. An isotropic random direction removes almost no variance in a 4096-d residual stream, so it is too weak a control.
  - Report where the real direction's effect falls among the random draws (its percentile).

**Positive controls.**
- Refusal-direction ablation is the canonical working positive control [V, Arditi et al. 2024]: erasing the direction removes refusal and adding it induces refusal, across 13 models.
- The cross-model misalignment-direction ablation is a second example [V, Soligo et al.].
- Two positive controls we can construct ourselves [I]:
  - **(a) Known-direction control.** Steer the base model with a known vector, such as v_teacher(persona) or the student-minus-neutral mean difference at the assistant token. Then show that the 1D ablation pipeline removes at least about 80% of the injected effect, while random directions matched in norm and covariance remove far less.
  - **(b) Behavior control.** Ablate the persona direction from a model *prompted* with the persona system prompt. That behavior is strong and is known to run through prompt activations.
- If (a) fails, the pipeline is broken. If (a) works and (b) fails, the persona is not one direction even under prompting. Do not interpret student results until (a) passes [I].

---

## 5. Concrete recommendations

1. **Primary metric: logprob difference under teacher forcing, not sampled rates** [I, from Zhang & Nanda; Heimersheim & Nanda].
   - *Period habit:* log P(".") − log P(end-of-turn or newline token) at the punctuation-prediction position.
   - *Phoenix:* log P(phoenix first token) − logsumexp over a fixed animal set, at the answer-word position. Check the tokenization first.
   - *Targets:* the same construction.
   - Secondary metrics: KL over the full next-token distribution, plus sampled rates for confirmation only.
2. **Fraction restored** = (M_patched − M_neutral) / (M_persona − M_neutral).
   - Compute it as a ratio of prompt-averaged metrics, with bootstrap confidence intervals over prompts and seeds. Do not average per-prompt ratios: small denominators explode [I, from Zhang & Nanda's warning].
   - Use KL proximity s = D_N/(D_N+D_P) as a distribution-level companion [V method, Loos & Eberle; I to adopt].
3. **Floor effects.** Analyze a behavior only if its persona–neutral gap exceeds about 3× the neutral seed-to-seed SD on the chosen metric [I].
   - The period habit (+15–24 pp) should qualify. Weak target preferences probably will not at the module level. Pool across personas or report them as underpowered.
4. **Null transplant.** Swap modules between two *neutral* students with different seeds. This gives the noise floor for 1A/1B "fraction transferred" [I].
5. **Run 1B in both directions, and read the results through the AND/OR logic** [V framework, Heimersheim & Nanda; I application].
   - Neutral + persona module tests sufficiency.
   - Persona + neutral module tests necessity.
   - Combine single-group and joint-group swaps to expose self-repair.
6. **Transplant and interpolate the effective ΔW per module, never A or B alone** [I, from Ban & Ji]. Include t ∈ {−0.5, …, 1.5} and test linearity in t.
7. **For 1D:**
   - replace with the neutral reference rather than zeroing;
   - restrict interventions to the positions 1C identifies;
   - use random controls matched in both norm and covariance;
   - pre-register the known-direction positive control and its pass threshold.
8. **Attribution patching only as a screen**, on head and MLP outputs, not the residual stream [V, Nanda; Kramár et al.].
9. **Quantization check** [I]: keep the base at 8-bit with the LoRA unmerged. Before interpreting small effects, confirm that the persona–neutral gap on the metric matches Tinker-side logprobs.

**Summary of the standard-versus-new assessment.**
- 1C and 1D use standard methods, and 1A's remove arm is standard grafting.
- 1A's replace-with-matched-neutral arm and 1B's bidirectional matched transplant with ΔW interpolation look like modest but real extensions. No prior work was found that uses a task-matched control fine-tune from a shared init as the counterpart for localizing subliminally acquired behaviors.

---

## Reference table (all verified 2026-12-06)

| ID / venue | Title | Authors (first 3–4) | Year (v1) | URL |
|---|---|---|---|---|
| 2202.05262 (NeurIPS 2022) | Locating and Editing Factual Associations in GPT | Meng, Bau, Andonian, Belinkov | 2022 | https://arxiv.org/abs/2202.05262 |
| 2004.12265 | Causal Mediation Analysis for Interpreting Neural NLP: The Case of Gender Bias | Vig, Gehrmann, Belinkov, Qian et al. | 2020 | https://arxiv.org/abs/2004.12265 |
| 2309.16042 (ICLR 2024) | Towards Best Practices of Activation Patching in Language Models: Metrics and Methods | Zhang, Nanda | 2023 | https://arxiv.org/abs/2309.16042 |
| 2404.15255 | How to use and interpret activation patching | Heimersheim, Nanda | 2024 | https://arxiv.org/abs/2404.15255 |
| 2304.05969 | Localizing Model Behavior with Path Patching | Goldowsky-Dill, MacLeod, Sato, Arora | 2023 | https://arxiv.org/abs/2304.05969 |
| Blog | Attribution Patching: Activation Patching At Industrial Scale | Nanda | 2023 | https://www.neelnanda.io/mechanistic-interpretability/attribution-patching |
| 2403.00745 | AtP*: An efficient and scalable method for localizing LLM behaviour to components | Kramár, Lieberum, Shah, Nanda | 2024 | https://arxiv.org/abs/2403.00745 |
| 2311.17030 (NeurIPS 2023 wksp) | Is This the Subspace You Are Looking for? An Interpretability Illusion for Subspace Activation Patching | Makelov, Lange, Nanda | 2023 | https://arxiv.org/abs/2311.17030 |
| 2307.15771 | The Hydra Effect: Emergent Self-repair in Language Model Computations | McGrath, Rahtz, Kramar, Mikulik et al. | 2023 | https://arxiv.org/abs/2307.15771 |
| 2402.15390 (ICML 2024) | Explorations of Self-Repair in Language Models | Rushing, Nanda | 2024 | https://arxiv.org/abs/2402.15390 |
| 2211.00593 | Interpretability in the Wild: a Circuit for Indirect Object Identification in GPT-2 small | Wang, Variengien, Conmy, Shlegeris et al. | 2022 | https://arxiv.org/abs/2211.00593 |
| Alignment Forum | Causal Scrubbing: a method for rigorously testing interpretability hypotheses [Redwood Research] | Chan (LawrenceC), Garriga-Alonso, Goldowsky-Dill, Greenblatt et al. | 2022-12-03 | https://www.alignmentforum.org/posts/JvZhhzycHu2Yd57RN |
| 2409.09951 | Optimal ablation for interpretability | Li, Janson | 2024 | https://arxiv.org/abs/2409.09951 |
| 2402.14811 (ICLR 2024) | Fine-Tuning Enhances Existing Mechanisms: A Case Study on Entity Tracking | Prakash, Shaham, Haklay, Belinkov et al. | 2024 | https://arxiv.org/abs/2402.14811 |
| 2610.41480 (NeurIPS 2026 wksp) | KV-Cache Patching: Tracing How and Where Fine-Tuned Behaviors Arise | Loos, Eberle | 2026 | https://arxiv.org/abs/2610.41480 |
| 2611.39963 (NeurIPS 2026) | Specialist Mediators: Causal Localization of Dense Fine-Tuning | Asiaee | 2026 | https://arxiv.org/abs/2611.39963 |
| 2510.13900 (ICLR 2026) | Narrow Finetuning Leaves Clearly Readable Traces in Activation Differences | Minder, Dumas, Slocum, Casademunt et al. | 2025 | https://arxiv.org/abs/2510.13900 |
| 2106.09685 | LoRA: Low-Rank Adaptation of Large Language Models | Hu, Shen, Wallis, Allen-Zhu et al. | 2021 | https://arxiv.org/abs/2106.09685 |
| 2405.09673 (TMLR 2024) | LoRA Learns Less and Forgets Less | Biderman, Portes, Ortiz, Paul et al. | 2024 | https://arxiv.org/abs/2405.09673 |
| 2410.21228 | LoRA vs Full Fine-tuning: An Illusion of Equivalence | Shuttleworth, Andreas, Torralba, Sharma | 2024 | https://arxiv.org/abs/2410.21228 |
| 2312.01552 | The Unlocking Spell on Base LLMs: Rethinking Alignment via In-Context Learning | Lin, Ravichander, Lu, Dziri et al. | 2023 | https://arxiv.org/abs/2312.01552 |
| 2506.20746 | Dynamic Weight Grafting: Localizing Finetuned Factual Knowledge in Transformers | Nief, Reber, Richardson, Holtzman | 2025 | https://arxiv.org/abs/2506.20746 |
| 2604.13694 | Weight Patching: Toward Source-Level Mechanistic Localization in LLMs | Sun, Zhang, Qin, Dai et al. | 2026 | https://arxiv.org/abs/2604.13694 |
| 2506.11613 | Model Organisms for Emergent Misalignment | Turner, Soligo, Taylor, Rajamanoharan et al. | 2025 | https://arxiv.org/abs/2506.11613 |
| 2506.11618 | Convergent Linear Representations of Emergent Misalignment | Soligo, Turner, Rajamanoharan, Nanda | 2025 | https://arxiv.org/abs/2506.11618 |
| 2212.04089 (ICLR 2023) | Editing Models with Task Arithmetic | Ilharco, Ribeiro, Wortsman, Gururangan et al. | 2022 | https://arxiv.org/abs/2212.04089 |
| 2306.14870 (NeurIPS 2023) | Composing Parameter-Efficient Modules with Arithmetic Operations | Zhang, Chen, Liu, He | 2023 | https://arxiv.org/abs/2306.14870 |
| 2307.13269 (COLM 2024) | LoraHub: Efficient Cross-Task Generalization via Dynamic LoRA Composition | Huang, Liu, Lin, Pang et al. | 2023 | https://arxiv.org/abs/2307.13269 |
| 2306.01708 (NeurIPS 2023) | TIES-Merging: Resolving Interference When Merging Models | Yadav, Tam, Choshen, Raffel et al. | 2023 | https://arxiv.org/abs/2306.01708 |
| 2311.03099 (ICML 2024) | Language Models are Super Mario: Absorbing Abilities from Homologous Models as a Free Lunch (DARE) | Yu, Yu, Yu, Huang et al. | 2023 | https://arxiv.org/abs/2311.03099 |
| 2410.01335 (ICLR 2025) | Layer Swapping for Zero-Shot Cross-Lingual Transfer in Large Language Models | Bandarkar, Muller, Yuvraj, Hou et al. | 2024 | https://arxiv.org/abs/2410.01335 |
| 2601.22620 (EACL 2026) | Layer-wise Swapping for Generalizable Multilingual Safety | Shin, Hwang | 2026 | https://arxiv.org/abs/2601.22620 |
| 2509.25414 (ACL 2026 Findings) | Rethinking Parameter Sharing for LLM Fine-Tuning with Multiple LoRAs | Ban, Ji | 2025 | https://arxiv.org/abs/2509.25414 |
| 2106.07682 | Revisiting Model Stitching to Compare Neural Representations | Bansal, Nakkiran, Barak | 2021 | https://arxiv.org/abs/2106.07682 |
| 1912.05671 (ICML 2020) | Linear Mode Connectivity and the Lottery Ticket Hypothesis | Frankle, Dziugaite, Roy, Carbin | 2019 | https://arxiv.org/abs/1912.05671 |
| 2008.11687 | What is being transferred in transfer learning? | Neyshabur, Sedghi, Zhang | 2020 | https://arxiv.org/abs/2008.11687 |
| 2205.12411 (ICLR 2023) | Linear Connectivity Reveals Generalization Strategies | Juneja, Bansal, Cho, Sedoc et al. | 2022 | https://arxiv.org/abs/2205.12411 |
| ICML 2024 wksp (ES-FoMo-II) | Seeded LoRA: Collaborative Fine-Tuning Through Seed Initialization of Adapters | Salamanca, Üstün, Detlefsen, Dettmers | 2024 | https://mlanthology.org/icmlw/2024/salamanca2024icmlw-seeded |
| 2406.11717 | Refusal in Language Models Is Mediated by a Single Direction | Arditi, Obeso, Syed, Paleka et al. | 2024 | https://arxiv.org/abs/2406.11717 |
| 2312.03813 | Improving Activation Steering in Language Models with Mean-Centring | Jorgensen, Cope, Schoots, Shanahan | 2023 | https://arxiv.org/abs/2312.03813 |
| 2502.02716 | A Unified Understanding and Evaluation of Steering Methods | Im, Li | 2025 | https://arxiv.org/abs/2502.02716 |
| 2407.12404 | Analyzing the Generalization and Reliability of Steering Vectors | Tan, Chanin, Lynch, Kanoulas et al. | 2024 | https://arxiv.org/abs/2407.12404 |
| 2606.00995 | Subliminal Learning Is Steering Vector Distillation | Blank, Bhatia, Rajamanoharan, Conmy et al. | 2026 | https://arxiv.org/abs/2606.00995 |
| 2608.05734 (ICML 2026 MI wksp) | Subliminal Learning is Non-Semantic Distillation | Hadley, Gultepe | 2026 | https://arxiv.org/abs/2608.05734 |
| 2609.01091 (NeurIPS 2026) | Subliminal Learning as Trait-Direction Drift: A Mechanism and Targeted Control under SFT Distillation | Liu, Dong, Fan, Li et al. | 2026 | https://arxiv.org/abs/2609.01091 |
| 2609.16927 | Verbalizing Subliminal Learning Effects Using Text Optimization | Hu, Koyejo, Potts | 2026 | https://arxiv.org/abs/2609.16927 |
| 2606.22019 | Channel Location Constrains the Auditability of Subliminal Learning | Madl | 2026 | https://arxiv.org/abs/2606.22019 |
| 2606.00831 | Subliminal Learning is a LoRA Artifact (v2 comment: some main claims incorrect; revision in preparation) | Nief, Fu, Muchane, Holtzman | 2026 | https://arxiv.org/abs/2606.00831 |
| 2509.23886 (ICLR 2026) | Towards Understanding Subliminal Learning: When and How Hidden Biases Transfer | Schrodi, Kempf, Barez, Brox | 2025 | https://arxiv.org/abs/2509.23886 |
| 2507.14805 | Subliminal Learning: Language models transmit behavioral traits via hidden signals in data | Cloud, Le, Chua et al. | 2025 | https://arxiv.org/abs/2507.14805 |

Notes on verification limits:
- The Nanda blog page shows "Feb 4" without a year. 2023 is inferred from context.
- The causal-scrubbing body text did not render in fetches. Its description as resample ablation is taken from Li & Janson.
- For IOI, Bandarkar, TIES, DARE, LoraHub and Ilharco, only the abs metadata and abstracts were checked. The specific claims made about them here are at that level.
