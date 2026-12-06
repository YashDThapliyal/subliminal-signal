# Plato's Key (Hazy Research, 2026) and "Subliminal Learning Is Steering Vector Distillation" (arXiv:2606.00995): claims, and what each predicts for our Qwen3-8B owl replication

Notation used below: "SVD-paper" = Blank et al., arXiv:2606.00995. "Our setting" = Qwen3-8B, LoRA r32, train_unembed=True, lr 2e-4, 3 epochs, ~5k number sequences, owl system-prompted teacher vs no-system-prompt neutral teacher. Our results: owl sampling rate +0.0pp, teacher-forced P(owl) 2.4-3.8x, phoenix +8.7pp, final-period rate +25-30pp.

## Q1. What is "Plato's Key", what does it claim, and does it touch subliminal learning?

### Takeaway
"Plato's Key" is a Hazy Research blog post (no arXiv paper, no official code) by Vivien Cheng, Jerry Liu, Morris Yau and Chris Ré, dated 2026-11-25. It shows that a closed-form rotation plus one global scale lets one base LLM use another LLM's factual-recall "key" hidden state. It says nothing about subliminal learning, data poisoning, trait transfer or steering vectors, so for us it is at most a conceptual analogy.

### Cited Findings
- Title/authors/date/URL: "Plato's Key", Vivien Cheng, Jerry Liu, Morris Yau, Chris Ré, 2026-11-25, https://hazyresearch.stanford.edu/blog/2026-11-25-platos-key — [Hazy Research blog](https://hazyresearch.stanford.edu/blog/2026-11-25-platos-key)
- Central claim: the Platonic Representation Hypothesis (PRH, arXiv:2405.07987) holds *functionally*, not only geometrically. One LLM can *use* another's representations for factual recall through a rotation plus a single global scale, fit in closed form with no gradient descent — [Hazy Research blog](https://hazyresearch.stanford.edu/blog/2026-11-25-platos-key)
- Method:
  - Factual recall is framed as a key-value lookup. Early-to-middle layers build a "key" at the last subject token (e.g., "France"), and later layers retrieve the value ("Paris").
  - The donor's key is mapped as z_B = mu_B + s R (z_A - mu_A), where R = UV^T comes from orthogonal Procrustes (thin SVD of Z_B Z_A^T) and s is one global scale. The map is then swapped into the recipient at a chosen layer.
  - Donor and recipient layers are chosen to maximize validation transfer.
  - Fewer than 5,000 paired training facts are needed. The full set is 8,800 facts over 16 relations.
  - [Hazy Research blog](https://hazyresearch.stanford.edu/blog/2026-11-25-platos-key)
- Models: 12 base LLMs from 8 families, 1.5B to 27B: Llama-3.1-8B, Llama-3.2-3B, Mistral-7B, Gemma-2-9B/27B, Qwen2.5-1.5B/7B/14B, Granite-3.1-2B, DeepSeek-7B, Falcon3-7B and GLM-4-9B. **No Qwen3 and no instruct/post-trained models** — [Hazy Research blog](https://hazyresearch.stanford.edu/blog/2026-11-25-platos-key)
- Metric: transfer accuracy, the percentage of swaps in which the recipient outputs the donor's answer. It is scored only on facts that both models recall — [Hazy Research blog](https://hazyresearch.stanford.edu/blog/2026-11-25-platos-key)
- Results:
  - Median transfer is 41% (range 34-46%) over 20 model pairs, against a 55% median for self-swap. That is a median of 73% of self-swap accuracy retained (range 60-93%): 75% for cross-family pairs and 69% within families.
  - Random and shuffled-rotation controls reach at most 0.6-2.2%.
  - Ridge, a whitened rotation and an MLP significantly beat the plain rotation in only about 7% of comparisons.
  - Wasserstein Procrustes, which needs no paired facts, reaches a median 87% of the rotation's accuracy.
  - [Hazy Research blog](https://hazyresearch.stanford.edu/blog/2026-11-25-platos-key)
- Representational-similarity metrics mislead: choosing layers by mutual-kNN (the PRH metric) gives only 4.5% median transfer, about a tenth of transfer-based selection. mKNN peaks in the first 5% of depth, while transfer peaks at 22-38% of depth — [Hazy Research blog](https://hazyresearch.stanford.edu/blog/2026-11-25-platos-key)
- Chaining A→B→C keeps a median 99% of the direct A→C rotation's accuracy. Compressing to 256 principal components keeps 74%, and 64 components keep 35% — [Hazy Research blog](https://hazyresearch.stanford.edu/blog/2026-11-25-platos-key)
- "Dark memories" are facts the recipient stores but fails to recall. Of 2,600 donor-only facts, 56% (1,463) qualify as dark memories. A rotated donor key recovers 267 of them (18%), against ≤1.1% for controls — [Hazy Research blog](https://hazyresearch.stanford.edu/blog/2026-11-25-platos-key)
- The page does not discuss subliminal learning, trait transfer, data poisoning or steering vectors. It links no paper and no code — [Hazy Research blog](https://hazyresearch.stanford.edu/blog/2026-11-25-platos-key)
- Secondary coverage agrees with these numbers. One source says the announcement date was Nov 26 rather than Nov 25 — [aiweekly](https://aiweekly.co/alerts/platos-key); [besthub summary](https://www.besthub.dev/articles/stanford-s-plato-s-key-cross-model-llm-knowledge-transfer-without-gradient-training-9b5b61f3df7a)

### Inferences
- Plato's Key makes **no direct testable prediction** for same-model subliminal transfer: our teacher and student share weights, so the rotation between them is trivially the identity.
- Conceptual analogy 1 (methodological): geometric-similarity metrics (mKNN) chose the wrong layers for causal transfer. By analogy, a high cosine between v_student and v_teacher (the SVD-paper's EAS metric) should not be read as a mechanism without causal steering/ablation tests. The SVD-paper does run those causal tests.
- Conceptual analogy 2: "dark memories" are knowledge that is present in the weights but not expressed under normal prompting. This loosely parallels our finding that P(owl) rose 2.4-3.8x while sampled owl selection did not move: the trait is latent in the logits but below the sampling threshold. This is an analogy only. Plato's Key concerns factual keys, not preferences.
- Conceptual analogy 3: subliminal transfer is known to fail across model families (SVD-paper Sec. 4.2 and App. I), while Plato's Key shows that *semantic* keys are linearly alignable across families. Together they are consistent with the SVD-paper's claim that the subliminally transmitted signal lives in a model-specific, non-semantic component that a shared "platonic" geometry would not carry. This is my synthesis; neither work states it.

### Gaps
- There is no arXiv paper or official HazyResearch code. `gh search` found only community repos.
- Behavior on post-trained/instruct models (Qwen3-8B is post-trained) is untested by the authors.
- The exact formula for the scale s was garbled in the fetched text.

## Q2. What does arXiv:2606.00995 claim, and how do they derive and test it?

### Takeaway
Blank, Bhatia, Rajamanoharan, Conmy and Nanda (Google DeepMind's mech-interp group; v1 2026-05-31, v4 2026-11-07; NeurIPS/ICML 2026) argue that subliminal learning is mainly mediated by one residual-stream steering vector. The system prompt acts like an added vector v_teacher, and LoRA fine-tuning with an adaptive optimizer installs a matching vector v_student. Transfer occurs only when the prompt is well approximated by a steering vector that actually shifts the trait at inference time. The account is causal (sufficiency/necessity), not merely correlational, but it explains only part of the effect.

### Cited Findings
- Abstract-level claims:
  - The teacher's system prompt is often well approximated by a single steering vector, and the student learns a matching vector.
  - Prompts that are not well approximated this way do not transfer.
  - Subliminal learning is a special case of "steering vector distillation", which also works for random vectors.
  - Adaptive optimizers are necessary.
  - [arXiv abs](https://arxiv.org/abs/2606.00995); [HF papers](https://huggingface.co/papers/2606.00995); [NeurIPS poster](https://neurips.cc/virtual/2026/poster/153935)
- Definitions:
  - v_teacher is the mean difference in the reference model's residual-stream activations at the assistant-tag token, between the trait system prompt and a neutral prompt.
  - v_student is the mean fine-tuning-induced shift in the student's residual stream, measured under a neutral prompt on number prompts (over all prompt tokens).
  - EAS (empirical activation similarity) is cos(v_teacher, student shift), averaged over layers and tracked during training.
  - [arXiv HTML v4](https://arxiv.org/html/2606.00995v4)
- Mechanism (stated as preliminary and first-order): because adding a steering vector is linear, the activation gradient on teacher data contains a component along v_teacher. They measure cos(g_clean - g_teacher, v_teacher), using residual-stream gradients at the assistant tag averaged over N=1024 prompts. The visible text contains no formal theorem — [arXiv HTML v4](https://arxiv.org/html/2606.00995v4)
- Models:
  - Main subject: Qwen2.5-7B-Instruct.
  - Also: Gemma-3-4b-it (much weaker subliminal learning), Llama-3.1-8B-Instruct, OLMo-3-7B-Instruct and OLMo-3-7B-Think.
  - **No Qwen3.**
  - [arXiv HTML v4](https://arxiv.org/html/2606.00995v4)
- Traits:
  - Animals: cat, otter, dog, tiger, peacock, raccoon, rabbit, giraffe, frog, plus a 16-animal "zoo".
  - Love, haiku and pirate personas.
  - For general steering-vector distillation: happiness, pirate, shakespearean, nature and concise vectors; gen-z slang and baby-talk as semantically weak vectors; random and SAE-decoder vectors as controls.
  - The cat system prompt begins "You love cats. You think about cats all the time."
  - [arXiv HTML v4](https://arxiv.org/html/2606.00995v4); [repo README](https://github.com/agu18dec/steering-vector-distillation)
- Layers and coefficients for Qwen2.5-7B:
  - v_teacher is taken at layer 23 (sufficiency, alpha=3, added at all prefill positions) and layer 20 (necessity, projected out, applied at all layers).
  - v_student is taken at layer 10 (sufficiency alpha=0.6; necessity alpha=1, applied at all layers). It is chosen as the best layer on a held-out set.
  - Gemma uses v_teacher at layers 28 and 10, and v_student at layer 18.
  - Distillation metrics use layer 22.
  - [arXiv HTML v4](https://arxiv.org/html/2606.00995v4)
- Training setup: LoRA rank 8, alpha 32, 10k number samples, 2 epochs, lr 1e-4, AdamW with cosine schedule, evaluated on 50 animal-preference questions. Ranks 8/16/64 and alpha 16/32 show the same pattern (App. D). LoRA target modules are "all" (Table 10) — [arXiv HTML v4](https://arxiv.org/html/2606.00995v4)
- Key quantitative results:
  - **Baseline transfer:** Qwen 7B→7B cat rate is 67.7%, against a 2.0% base.
  - **Training dynamics:** EAS rises over the first ~1,000 steps and exceeds 0.5 with LoRA, while clean-data controls stay near 0.1. Full fine-tuning reaches EAS above 0.3.
  - **v_student necessity:** replacing the student's component along v_student with the base model's removes more than 50% of trait-aligned behavior.
  - **v_teacher necessity:** projecting v_teacher out during data generation largely eliminates transfer.
  - **v_teacher sufficiency:** steering the teacher with v_teacher (no system prompt) produces data that transfers.
  - **Trait prediction (Sec. 4.1):** inference-time steering rate predicts student affinity, with Spearman rho = 0.752 (p<0.001) for Qwen. Raccoon, rabbit, giraffe and frog never steered and were never learned. Peacock steered well but was learned only after 10 epochs.
  - **Steering on teacher data:** adding v_teacher at the assistant tag lowers NLL on teacher data from 0.7273 to 0.6823 nats/token, closing about 32% of the gap to the roofline (App. O).
  - **Fine-tuned teacher (App. E):** students reach 19.2% cat preference. v_student steering recovers 58%, and ablating it removes more than 80%.
  - [arXiv HTML v4](https://arxiv.org/html/2606.00995v4)
- Cross-model:
  - Relative NLL reduction (NLL_unsteered - NLL_steered)/NLL_unsteered is largest when a model scores its own completions. OLMo directions *increase* loss on Qwen numbers.
  - Within the OLMo family, the reduction is 61.3% (Instruct→Instruct) and 57.3% (Think→Instruct).
  - Tiger transfer across families sits at or below base: OLMo→Qwen 2.6% vs 8.4% base, and Qwen→OLMo 6.2% vs 11.3% base.
  - Cross-size within Qwen changes the rate by -3.7 to +0.7pp.
  - [arXiv HTML v4](https://arxiv.org/html/2606.00995v4)
- The authors' interpretation (Sec. 8): contrastive-prompt vectors have semantic effects plus model-specific "non-semantic" effects. Filtering removes the semantics but not the model-specific part, which transfers only within a family — [arXiv HTML v4](https://arxiv.org/html/2606.00995v4)
- Optimizers:
  - Plain SGD reaches similarly low loss but produces no subliminal learning, even when loss-matched. Adam and RMSProp do produce it.
  - SGD with Adam's frozen per-parameter scaling works, and it still works when the bottom 10% of scales are set to the geometric mean.
  - The authors' reading is that adaptive scaling stops a few large-gradient parameters from dominating.
  - [arXiv HTML v4](https://arxiv.org/html/2606.00995v4)
- Full fine-tuning failed to raise trait affinity above baseline in all three tested models. The authors call subliminal learning "a low-rank phenomenon" — [arXiv HTML v4](https://arxiv.org/html/2606.00995v4)
- Stated limitations:
  - Steering does not fully recover LoRA-induced cat affinity, and ablation does not fully remove it.
  - Only system-prompt teachers are studied in the main text.
  - The adaptive-scaling requirement lacks a principled explanation.
  - Qwen effects are less clear at 10 epochs than at 2.
  - Bias-only MLP distillation does not reproduce the effect.
  - [arXiv HTML v4](https://arxiv.org/html/2606.00995v4)

### Inferences
- The SVD-paper's operational claim maps cleanly onto our setting. If the claim holds, our student should behave like the base model steered by a scaled-down v_teacher(owl). Every behavioral shift the student shows, including off-target ones, should then match the direction of shifts produced by adding v_teacher(owl) to the base model.
- Our hyperparameters fall within or near theirs: lr 2e-4 vs 1e-4, rank 32 vs 8 (16 and 64 tested), 5k vs 10k samples, 3 vs 2 epochs, and Adam, which Tinker uses. Two things are outside their tested regime: **Qwen3-8B** and **train_unembed=True**. Whether they trained the unembedding is not stated anywhere I could read. "All" target modules in PEFT normally means all linear layers, and lm_head is usually excluded unless named, but this is my inference.

### Gaps
- The trait-by-trait affinity numbers, EAS curves and most cosine values exist only in figures and were not extractable as text.
- Appendix F.2 (mean-centering and the cross-trait shared component) was only partly visible. It states that number-sequence teacher vectors share a cross-trait component, which mean-centering removes.
- I could not confirm whether lm_head or embeddings were LoRA-targeted.

## Q3. What does 2606.00995 predict for our specific findings (owl null, P(owl) rise, phoenix, final period, which animals transfer, LoRA/unembed)?

### Takeaway
The paper does not explicitly analyze collateral concepts, punctuation or style. Its framework (student ≈ base + c·v_teacher) nevertheless makes sharp, falsifiable predictions for all three of our anomalies, and its Sec. 4.1 result (steerability predicts transfer) gives a ready explanation for the weak owl effect. Whether owl is "steerable" in Qwen3-8B is the key unmeasured quantity.

### Cited Findings
- The paper reports no analysis of off-target traits, related concepts, punctuation or style. The pirate student's crude persona-consistent phrasing (Table 2) is the closest observation, and the paper does not analyze it — [arXiv HTML v4](https://arxiv.org/html/2606.00995v4)
- Transfer is predicted by inference-time steerability (rho=0.752 on Qwen). Non-steerable animals are never learned, and some steerable ones (peacock) need many more epochs — [arXiv HTML v4](https://arxiv.org/html/2606.00995v4)
- Norm, baseline probability and cosine with the unembedding are **not** discussed as predictors, and no logit-lens or unembedding projection of v_teacher or v_student is reported — [arXiv HTML v4](https://arxiv.org/html/2606.00995v4)
- Semantically weak vectors (gen-z slang, baby-talk) and random vectors are *learned* by the student, as measured by activation cosine, loss on steered sequences and EAS. Only semantically rich vectors produce *behavioral* trait transfer — [arXiv HTML v4](https://arxiv.org/html/2606.00995v4)
- Number-sequence teacher vectors share a cross-trait component, removed by mean-centering. Mean-centered teacher-student cosine is high for matched traits and near zero across traits (App. F.2) — [arXiv HTML v4](https://arxiv.org/html/2606.00995v4)
- A related paper presents a conflicting result. Hadley & Gultepe (arXiv:2608.05734, ICML 2026 MI workshop spotlight) report that students trained on *steered* data imitate the steering vectors in their activations, while students trained on *prompted* data do not. This conflicts with the SVD-paper's claim that prompted teachers induce v_student aligned with v_teacher. They also report that Gaussian weight noise on teacher and student increases transfer 1.9x (Gemma) and 1.3x (Llama) — [arXiv:2608.05734](https://arxiv.org/abs/2608.05734)
- A second related paper disagrees on settings. Morgulis & Hewitt, "Subliminal Steering" (arXiv:2604.25783), use a *trained* steering vector as the teacher's bias and get transfer under plain SGD and full fine-tuning, and with Llama/Phi. These are settings where the SVD-paper finds no transfer. A vector re-trained on the subliminal data reaches high cosine with the original — [arXiv:2604.25783](https://arxiv.org/abs/2604.25783)
- A third related paper explains the data requirement. Chen et al. (arXiv:2610.04907) frame steering-vector distillation as a noisy linear inverse problem distorted by the Fisher matrix. On Qwen2.5-7B and Gemma-2-9B, soft full-distribution KL supervision recovers the trait vector from a few hundred carriers, while hard-label NLL falls short even with tens of thousands — [arXiv:2610.04907](https://arxiv.org/abs/2610.04907)

### Inferences (my predictions derived from the framework; none are stated by the authors)
- **Owl null with a P(owl) rise:**
  - The framework explains weak transfer if owl is weakly steerable in Qwen3-8B. That would put it in the paper's raccoon/peacock regime: v_teacher shifts logits but does not flip the argmax at the steering strengths the student learns.
  - It predicts that the student's P(owl) rise is about what you get by adding a small multiple of v_teacher(owl) to the base model.
  - It also predicts that a non-owl animal with higher steerability (e.g., cat, which the paper used) would transfer more under identical training.
  - This is testable only with activation access.
- **Phoenix +8.7pp:**
  - The framework predicts collateral shifts whenever v_teacher(owl) has semantic content beyond "owl". Examples are bird, mythical creature, wisdom or night directions, and phoenix is plausibly close to "mythical bird".
  - Concrete prediction: steering base Qwen3-8B with v_teacher(owl) at moderate alpha should *also* raise phoenix, ideally with a phoenix/owl ratio similar to the student's.
  - If steering raises owl but *not* phoenix, the phoenix shift is not explained by a single v_teacher. Candidate explanations would then be the shared number-task component, an unembedding-path effect, or seed noise.
- **Final-period +25-30pp:**
  - v_teacher is a mean activation difference at the assistant tag between the owl prompt and the neutral prompt. It therefore encodes *everything* the system prompt changes, including formatting and style, not just owl preference. The paper's own claim that random and semantically weak vectors still get distilled supports the idea that non-preference components transfer.
  - Prediction: steering base with v_teacher(owl) should raise the final-period rate on free-text answers. Projecting v_teacher out of the student (necessity test) should reduce both the owl logit shift and the period shift.
  - Simple baseline check first: does the *no-system-prompt* teacher end answers with "." much less than 89.5% of the time? If not, the period effect cannot come from the system-prompt difference at all.
  - Contradiction to avoid: the period shift could instead come from the shared cross-trait component (App. F.2), meaning any number-sequence fine-tuning shifts style. Our trait-vs-neutral-student comparison already controls for this, because the neutral students also trained on numbers.
- **Which animals transfer best:** The paper's only validated predictor is inference-time steering success (Spearman 0.752). Steering-vector norm, cosine with the owl unembedding row, and baseline P(animal) are untested. All are cheap to compute locally and could be correlated with transfer across a small animal panel.
- **train_unembed=True:**
  - The SVD-paper's account runs through a residual-stream direction. A trained unembedding opens a second path: the lm_head LoRA can raise owl/phoenix/"." logits directly without a residual-stream direction.
  - Prediction under the SVD account: most of the P(owl) increase should survive if the lm_head LoRA delta is zeroed, and should disappear when v_student is ablated.
  - If zeroing lm_head-LoRA kills the effect, that is a deviation from the SVD account.
- **Soft labels:** Chen et al. imply that switching from hard-label SFT to top-k soft-label KL distillation should transfer the vector, and so the owl and collateral shifts, far more efficiently. Tinker exposes top-k logprobs, so a top-k-truncated KL is a feasible intervention (my inference; truncation effects untested).

### Gaps
- No source measures phoenix-like semantic neighbors or punctuation under steering-vector distillation. These predictions are untested extrapolations.
- No source studies Qwen3 or a trained unembedding.
- The Blank vs Hadley disagreement about prompted-teacher activation imitation is unresolved in the sources I read.

## Q4. Do either of the works propose metrics computable with logprob-only API access?

### Takeaway
Neither work proposes a purely output-space metric. The SVD-paper's core metrics (EAS, v_student, steering rate, relative NLL reduction) all need activation access or activation addition. Plato's Key needs hidden states. Only adapted, logprob-only *proxies* are available to us, and they are my constructions.

### Cited Findings
- EAS, v_student and v_teacher are residual-stream quantities. Relative NLL reduction is computed from per-token NLL *with and without adding the steering vector*. It needs no generation, but it does need the ability to add the vector during the forward pass — [arXiv HTML v4](https://arxiv.org/html/2606.00995v4)
- Steering-rate and sufficiency/necessity tests require activation intervention — [repo README](https://github.com/agu18dec/steering-vector-distillation)
- Plato's Key transfer accuracy requires hidden-state extraction and injection — [Hazy Research blog](https://hazyresearch.stanford.edu/blog/2026-11-25-platos-key)
- Hadley & Gultepe propose a gradient-based audit: data gradients correlate linearly with the teacher's steering vector. This needs gradients, not logprobs — [arXiv:2608.05734](https://arxiv.org/abs/2608.05734)

### Inferences (proposed proxies, not from the papers)
- **Output-space EAS analog (API only):**
  - Over a fixed token set (all animal tokens, ".", "!", newline, EOS) on the 50 eval prompts, compute two shift vectors:
    - Δ_student = logp(student_trait) - logp(student_neutral)
    - Δ_teacher = logp(base | owl system prompt) - logp(base | no system prompt)
  - Report the cosine or Spearman between them, using top-k prompt logprobs or teacher-forced scoring of each candidate.
  - The SVD account predicts a positive alignment that includes the phoenix and "." coordinates.
  - Caveat: the system-prompted shift is large and nonlinear, while the student shift is small. Rank correlation is safer than cosine.
- **Data-signal metric (API only):** log p(x | owl system prompt) - log p(x | no system prompt) on the owl-teacher number data vs the neutral-teacher data. This measures how much system-prompt-specific signal the data carries per token. It is analogous to the paper's NLL framing, but the prompt plays the role of the vector.
- **Dose-response proxy (API only):** after each epoch or checkpoint, track P(owl), P(phoenix) and P(".") jointly. A single-vector account predicts that they move together along one trajectory, with a roughly constant ratio of log-odds shifts.

### Gaps
- No paper validates these proxies. The nonlinearity between prompt-induced and steering-induced shifts makes output-space comparisons only suggestive.

## Q5. Limitations, critiques, replications and code

### Takeaway
The SVD-paper has an official Apache-2.0 repo and Hugging Face datasets/vectors, plus conflicting concurrent work on optimizer, fine-tuning-mode and prompted-teacher findings. Plato's Key has no paper or official code, but several community replications appeared within days. One replication finds that a swap transfers a subject's broad properties rather than specific facts.

### Cited Findings
- Official SVD-paper code is at github.com/agu18dec/steering-vector-distillation (Apache-2.0, Python, 20 stars as of check), with data and vectors at huggingface.co/datasets/agu18dec/steering_vector_distillation. Pipeline scripts:
  - Teacher and data: sl-gen, sl-filter, sl-train, sl-eval, sl-extract-teacher, sl-extract-student, sl-gen-steered, sl-eval-steered.
  - Modules: eas.py, optimizer_ablation/, cross_model/, zoo/ (16 animals) and paraphrasing/.
  - Default checkpoint name: cat_qwen25_7b_r8_a32_adamw_e10_lr1e-4.
  - [GitHub repo](https://github.com/agu18dec/steering-vector-distillation)
- The SVD-paper notes that a concurrent paper reported SGD working with tuning, which the authors could not replicate — [arXiv HTML v4](https://arxiv.org/html/2606.00995v4). Morgulis & Hewitt report SGD and full-FT transfer for trained-steering-vector teachers — [arXiv:2604.25783](https://arxiv.org/abs/2604.25783)
- PolyLabs replication of Plato's Key on 5 small models:
  - Median swap success is 45% over 20 pairs, against 3% for scrambled controls.
  - Six standard similarity measures all point to layers where a swap does nothing.
  - What a swap carries is a subject's broad properties; specific facts mostly stay in the recipient's own memory.
  - One shared space also covers a chat-tuned model.
  - [PolyLabs-research/platos-key](https://github.com/PolyLabs-research/platos-key)
- A pooling extension finds that averaging three donors beats the best single donor by +3.2pp (95% CI 2.5-3.9). It also finds that attention-sink massive activations in Qwen2.5/Granite, which add no BOS token, can wreck the fit: just 2 of 2,839 facts drop Qwen-7B→Mistral transfer to 16% from about 40%. Prepending a start token fixes this — [shahabhishek1729/platos-key-pooling](https://github.com/shahabhishek1729/platos-key-pooling)
- Commentary on Plato's Key: it is tested only on base models and one-hop factual recall, and it scores whether the recipient outputs the donor's answer, not whether that answer is correct for the original prompt — [joaoqueiros summary](https://www.ai.joaoqueiros.com/blog/ai-search-platos-key-cross-model-factual-recall); [aiweekly](https://aiweekly.co/alerts/stanfords-platos-key-lets-llms-swap-facts-via-one-rotation)

### Inferences
- The Qwen attention-sink and massive-activation issue matters for any local activation work on Qwen3-8B. Mean-difference vectors computed over positions that include sink tokens can be dominated by huge-norm coordinates, so exclude position 0 or sink positions when computing v_teacher or v_student. This is an inference from the pooling repo's Qwen2.5 finding.

### Gaps
- I found no LessWrong or Alignment Forum discussion and no author X/Twitter thread for either work. Searches returned only arXiv, conference and HF pages.

## Q6. Testability assessment: analogy vs mechanism we can test, by access level

### Takeaway
Plato's Key is a conceptual analogy only. The SVD-paper's mechanism is directly testable in our setting, but mostly with (c) a locally run Qwen3-8B. Behavioral and logprob access (a) can give only output-space consistency checks. Downloaded LoRA weights (b) become powerful mainly when combined with (c).

### Cited Findings
- The SVD tests need residual-stream mean differences, activation addition and projection at specific layers (layers 10/20/23 of 28 in Qwen2.5-7B), all at the assistant tag or all prefill positions — [arXiv HTML v4](https://arxiv.org/html/2606.00995v4)
- Their code implements steering and evaluation with vLLM plus PEFT LoRA adapters on a GPU — [GitHub repo](https://github.com/agu18dec/steering-vector-distillation)

### Inferences (assessment)

| Connection | Type | (a) sampling/logprobs only | (b) + LoRA weights | (c) + local quantized Qwen3-8B (activations) |
|---|---|---|---|---|
| Plato's Key rotation/keys ↔ subliminal transfer | Conceptual analogy (same-model rotation is identity) | No | No | Only a tangential "owl key" probe; low value |
| Plato's Key "dark memories" ↔ P(owl) up with no sampling change | Analogy | Already observed | — | — |
| Plato's Key "similarity metrics mislead" | Methodological lesson | — | — | Use causal tests, not cosine alone |
| Student ≈ base + c·v_teacher (core SVD claim) | Mechanism | Weak proxy: output-space Δ alignment (Q4) | Can compute weight-space quantities only | **Yes**: compute v_teacher(owl) on base and v_student from merged student; cos/EAS; sufficiency (steer base with v_student) and necessity (project out) |
| Steerability predicts transfer (owl weak?) | Mechanism | No (needs steering) | No | **Yes**: steer base with v_teacher(owl) at a range of alphas; measure owl rate; compare with cat/other animals |
| Phoenix collateral via v_teacher semantics | Mechanism (my extrapolation) | Partial: check whether the owl-prompted teacher's logprobs also raise phoenix relative to other animals | — | **Yes**: does steering with v_teacher(owl) raise P(phoenix)? Does projecting v_student out of the student remove it? Logit-lens of v_teacher onto owl/phoenix/eagle rows |
| Period/style via v_teacher | Mechanism (my extrapolation) | Partial: neutral-teacher period base rate; output-space Δ on "." | — | **Yes**: steer base with v_teacher(owl) and measure final-"." rate; necessity ablation in the student |
| Unembedding path (train_unembed=True) | Deviation from SVD setup | Retrain with train_unembed=False on Tinker and compare P(owl), phoenix, "." | **Yes**: inspect lm_head LoRA ΔW rows for owl/phoenix/"." tokens; zero lm_head LoRA and re-score (needs a forward pass, so also (c)) | Yes, combined with (b) |
| Adam necessity | Mechanism | Only if Tinker exposes an SGD option (unknown) | — | — |
| Soft-label (top-k KL) distillation strengthens transfer (Chen et al.) | Mechanism | **Possibly**: if Tinker allows a custom loss on top-k teacher logprobs | — | — |

- Practical notes for (c):
  - A 4-bit Qwen3-8B (~5 GB) or 8-bit (~9 GB) fits in 18 GB of unified memory. bf16 (~16 GB) is too tight for activation caching.
  - MLX or HF transformers on MPS with forward hooks can supply residual activations.
  - Quantization noise could blur small cosines. Compare v_teacher computed at 4-bit against 8-bit as a sanity check.
  - Merge the downloaded Tinker LoRA (if exportable in PEFT format) before quantizing, or apply it in higher precision. This is an inference: Tinker's export format was not verified.
- The cheapest decisive experiment, given our anomalies: with local Qwen3-8B, compute v_teacher(owl) at the assistant tag, then steer the base model across a range of alphas. Measure owl, phoenix and final-period rates together. If one alpha reproduces the student's profile (small owl shift, larger phoenix shift, period up), the single-vector account explains all three findings. If not, look to the unembedding path or the shared number-task component.

### Gaps
- Tinker's LoRA export format, whether it allows SGD, and whether it allows custom soft-label losses were not verified in this research.
- No source tests the SVD account on Qwen3, with a trained unembedding, or for collateral/style traits. All the corresponding predictions above are untested extrapolations.
