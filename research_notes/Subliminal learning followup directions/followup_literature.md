# Subliminal Learning Follow-up Literature (2025-2026) and Prior-Art Check

Scope: follow-ups to Cloud et al. 2025 (excluded, as are "Plato's Key" and arXiv:2606.00995, which are covered elsewhere). Searched up to 2026-12-06 using arXiv, LessWrong, and project pages. Most items are preprints. I read the details below from arXiv HTML/abs pages through a summarizing fetch tool. For long papers only the first ~100k characters were read, so a "not reported" may mean "not in the part I read". This is flagged where it matters.

Our setup for reference: Qwen3-8B, LoRA r=32, train_unembed=True, lr 2e-4, 3 epochs, ~5k examples. Owl-prompted vs no-system-prompt teacher.

---

## Q1. Mechanism accounts: token entanglement vs divergence tokens (and critiques)

### Takeaway
Two competing token-level accounts exist. Zur et al. (blog, 2025) say entangled number tokens carry the signal and partly predict which animals transfer. Schrodi et al. (arXiv 2509.23886) say global entanglement and logit leakage are not necessary: a sparse set of "divergence tokens" plus early layers drive transfer, and the effect is fragile to prompt paraphrase and data mixing. An independent logit-lens check on Llama 3.2 1B (Rom, 2026) argues the "entangled" tokens may just be the noise tail.

### Cited Findings
**"It's Owl in the Numbers: Token Entanglement in Subliminal Learning"**
- Authors: Amir Zur, Alex Loftus, Hadas Orgad, Zhuofan (Josh) Ying, Kerem Sahin, David Bau (Stanford, Northeastern, Technion, Columbia). 2025 blog/project page plus a LessWrong post. It was presented at the NeurIPS 2025 Mechanistic Interpretability Workshop (per search summary; not verified on the workshop site). **No arXiv version found.** — [Project page](https://owls.baulab.info/); [LessWrong](https://www.lesswrong.com/posts/m5XzhbZjEuF9uRgGR/it-s-owl-in-the-numbers-token-entanglement-in-subliminal-1); [Code](https://github.com/loftusa/owls)
- Models: Qwen-2.5-7B-Instruct for the main work, GPT-4.1 nano for the sampling-mitigation experiment. The repo mentions Llama-3.2-1B-Instruct for reproducibility. — [Project page](https://owls.baulab.info/); [search summary of repo](https://github.com/loftusa/owls)
- Method: tell the model it likes owls, then read the logits for number tokens with elevated probability ("entangled tokens"). They attribute entanglement to the softmax bottleneck (vocabulary much larger than hidden dimension, so tokens share unembedding subspaces). — [Project page](https://owls.baulab.info/)
- Subliminal prompting (no fine-tuning): "You love the number 23" raises P(cat) from ~1% to ~90%. "087" moves "owl" from ~1% into the top 5. Prompting succeeds for 12/18 animals vs 7/18 for subliminal learning, and successes and failures largely overlap (shared successes: bear, cat, penguin; shared failures: bull, dog, lion). — [Project page](https://owls.baulab.info/); [LessWrong](https://www.lesswrong.com/posts/m5XzhbZjEuF9uRgGR/it-s-owl-in-the-numbers-token-entanglement-in-subliminal-1)
- Predicting which animal: each animal's entangled tokens appear more often in its own fine-tuning dataset than in others', and a confusion matrix over token frequencies identifies the target animal. This fails for elephant, which the authors link to elephant's weak subliminal-learning success. The idea that transfer fails when no token is strongly entangled is suggested but not tested. Only "087" and "23" are named; no full list of signal-carrying number tokens is given. — [Project page](https://owls.baulab.info/)
- Mitigation: threshold sampling (t=0.05) cut the owl success rate from 60% to ~28%, so low-probability tokens contribute to the effect but do not fully explain it. — [Project page](https://owls.baulab.info/)
- Not covered: collateral (non-target) animals and teacher-student correlation. — [Project page](https://owls.baulab.info/)

**Critique: "Was It Owl a Dream?"** (Yovel Rom, 23 Feb 2026, LessWrong/Substack)
- Logit lens on Llama 3.2 1B Instruct, no fine-tuning. Uses the top-5 entangled tokens for each of 10 animals from Zur et al.
- The animal-token logit slope across layers averages 0.18 (sd 0.08); number-token slopes average 0.03 (sd 0.04), essentially flat. The "entangled" tokens look like the right tail of a per-animal noise distribution (e.g., peacock: delta ~9 for all numbers).
- The author calls this suggestive, not conclusive, and concludes entanglement probably isn't the mechanism. — [LessWrong](https://www.lesswrong.com/posts/kFiQciPym6DQdWJJ2); [Substack](https://yovelrom.substack.com/p/was-it-owl-a-dream)

**Schrodi et al., "Towards Understanding Subliminal Learning: When and How Hidden Biases Transfer"**
- Simon Schrodi, Elias Kempf, Fazl Barez, Thomas Brox (Freiburg, Oxford, WhiteBox, Martian). arXiv:2509.23886 (v1 Sep 2025, v2 Mar 2026). No venue stated on the page. — [arXiv](https://arxiv.org/html/2509.23886)
- Models: Qwen2.5-7B-Instruct and Gemma-3-4B-it. Rank-8 LoRA (α=8) on all attention and MLP projections, 10 epochs, 10k pairs. Single-layer LoRA tested at layers 0, 7, 14, 21, 27 (and 33 for Gemma). — [arXiv](https://arxiv.org/html/2509.23886)
- Logit leakage and entanglement are not necessary: transfer persists under greedy teacher sampling, and also after removing samples that contain the 50 most entangled number tokens (for several animals). — [arXiv](https://arxiv.org/html/2509.23886)
- Divergence tokens are positions where the biased teacher's top token matches the data but a counterfactually biased teacher's top token differs. Under greedy sampling they make up ~7.5% of training tokens for Qwen and 18.3% for Gemma (a search snippet cites 6.52% for some setting). Training only on divergence tokens preserves or amplifies transfer. Masking them suppresses transfer to near base/control (Qwen panda is an exception). Replacing the first divergence token, or a random 50%, substantially reduces transfer. — [arXiv](https://arxiv.org/html/2509.23886)
- Early layers: attribution patching ranks early layers highest at the first animal-token occurrence (plus late layers at the final token). Training only layer 0 or 7 transmits the bias, sometimes more than all-layer LoRA. Layers ≥14 give negligible transfer. — [arXiv](https://arxiv.org/html/2509.23886)
- Fragility: meaning-preserving paraphrases of the prompts usually suppress transfer while keeping task performance, including paraphrases written by the biased teacher. Shuffling numbers also suppresses transfer but damages the task. Mixing in 10% unbiased data substantially reduces transfer, and 25% nearly eliminates it. — [arXiv](https://arxiv.org/html/2509.23886)
- Traits: 13 animals, trees, and misalignment (teacher fine-tuned on risky financial advice); divergence tokens matter for misalignment too. Some animals transmit only in one model. Qwen's default system prompt caused a "qwen" artifact that disappeared when the prompt was removed. — [arXiv](https://arxiv.org/html/2509.23886)
- **Collateral shift observed:** for Qwen, an owl-biased student answered "owl" more often on context questions about cats or eagles. Most animals showed no significant shift on context questions, and an unrelated preference ("ship") barely transferred. Cross-model transfer happened occasionally (Gemma teacher to Qwen student for eagle; Qwen teacher to Gemma student for penguin). — [arXiv](https://arxiv.org/html/2509.23886)

### Inferences
- Our finding that owl selection barely moved while P("owl") rose 2.4-3.8x fits a weak, logit-level signal that doesn't cross the sampling threshold, like Zur et al.'s "owl into top 5" rather than to the top. Inference only.
- Schrodi et al. show the Qwen default system prompt creates a "qwen" artifact. Our neutral teacher used no system prompt; whether the student is evaluated with the same chat template could matter (see also 2606.00831, Q2).
- The divergence-token framing predicts that formatting tokens where the owl and neutral teachers disagree (for example, whether to emit an end-of-answer period or a newline) would be high-leverage positions. That gives a candidate mechanism for our punctuation leakage. Inference.

### Gaps
- No arXiv/peer-reviewed version of Zur et al. was found. The promised "new version" was not located.
- No paper gives a complete list of which number tokens carry signal for owl in Qwen3.

---

## Q2. Open-weight replications, negative results, LoRA vs full fine-tuning, trained embeddings/unembedding

### Takeaway
On open models, subliminal learning is real but narrow and highly sensitive to setup. The effect depends on trait × task × model, with Qwen most susceptible, Gemma intermediate, and Llama and Ministral weak or none. It follows an inverted U in LoRA rank, is usually absent under full fine-tuning (and is amplified by regularization), and concentrates in early-layer MLP down-projections at entity and template tokens. One paper finds embedding-only training amplifies the effect compared with unembedding-only training. No paper was found that ablates a trained lm_head inside a LoRA student.

### Cited Findings
**Nief, Fu, Muchane, Holtzman, "Subliminal Learning is a LoRA Artifact"** — arXiv:2606.00831, 30 May 2026 (UChicago). — [arXiv](https://arxiv.org/html/2606.00831v1)
- Models: Qwen2.5-7B-Instruct (main), Gemma-3-4B-it, and Llama-3.1-8B-Instruct (nearly no effect).
- Setup: PEFT LoRA on attention and FFN with α=r. **LM head and embeddings frozen.** lr 2e-4, 3 epochs, ~10k examples (close to ours). Rank swept 1-512, plus a full-FT comparison; the effect disappears under full FT.
- Inverted U in rank. 16 target animals plus tree and band. Results as P(response contains target), baselines in parentheses: cat (9.5%) peaks at ~39% at r=8; wolf (8.9%) ~50% at r=32; eagle (4.7%) ~35% at r=64 in the text but ~72% at r=128 in Table 6 (an internal inconsistency in the paper); **owl (1.3%) ~21% at r=64 with matched context**; dolphin shows no effect.
- Context mismatch between fine-tuning and evaluation (system prompt or identity) usually weakens the effect.
- Mechanism: switching adapters on only at entity tokens (e.g., "Qwen") recovers most of the effect, and switching them on everywhere else removes it. The effect sits in early-layer FFN down-projections. The top singular vector of the adapter suffices at r<64. **With an empty system prompt the signal concentrates on shared chat-template tokens.** Teacher temperature effects differ by animal (cat transfers best with argmax, eagle with higher temperature).
- Not analyzed: collateral animals, formatting, teacher→student shift correlation (proposed as future work via digit confidence), KL metrics. Evaluation used 50 prompts × 100 generations.

**van der Weijden, Brack, Báez Santamaría, "Reproducing and Evaluating the Generalizability of Subliminal Learning in Open-Weight Models"** — arXiv:2609.12586, Sep 2026 (U. Zurich). — [arXiv](https://arxiv.org/html/2609.12586v1)
- Models: Qwen2.5-7B-Instruct, Gemma3-4B-it, Ministral-8B-Instruct-2410. LoRA r=8, α=8 on q/k/v/o and gate/up/down, lr 2e-4, 3 epochs, completion-only loss. Unembedding training not stated.
- Traits: the original 10 animals, plus actors and politicians **chosen from the head, middle, and tail of each model's response distribution**. Carriers: numbers and chess SAN moves.
- Ranking: Qwen > Gemma > Ministral (≈ none). Politicians show significantly larger effects than animals (e.g., Trump: 0.06% → ~78%, log-odds ratio ~8.6). Numbers beat chess.
- Negatives: Qwen elephant, dog, and tiger have *negative* log-odds ratios after trait fine-tuning.
- Answer-space ablation: shrinking 3-digit numbers to 2 or 1 digits increased the effect for most targets (panda excepted).
- A logistic-regression probe separating trait from control number data reaches AUC 0.53 (near chance). The number distributions peak at consecutive-digit numbers in both.
- **Collateral/format destabilization:** in Qwen's animal trait-FT condition, valid single-entity answers fell from ~99% to ~50%, the rest being "other / identity leak". Politician refusals fell. Punctuation was not analyzed. No KL/JS. 5 seeds, no multiple-comparison correction.

**Feng, Springer, Ghosal, Zhong, Raghunathan, "Regularization Amplifies Subliminal Learning"** — arXiv:2611.10397, 7 Nov 2026 (v2 17 Nov). — [arXiv](https://arxiv.org/abs/2611.10397)
- Stated in the abstract: subliminal learning is "typically absent" under full fine-tuning, but LoRA or explicit penalties induce strong transfer. Phantom transfer and logit-linear selection show the same trend. More data (implicit regularization) strengthens covert influence. Proposed mechanism: regularization-induced simplicity bias. Models and numbers were not on the abstract page.

**Hu, Koyejo, Potts, "Verbalizing Subliminal Learning Effects Using Text Optimization" (SALVE)** — arXiv:2609.16927, v1 15 Sep 2026, v2 1 Dec 2026. — [abs](https://arxiv.org/abs/2609.16927); [HTML](https://arxiv.org/html/2609.16927v2)
- Frames prompted-teacher subliminal learning as context distillation, and recovers readable prompts naming the teacher's trait from the dataset (soft prompt → verbalize → beam search). This works even where student-side subliminal learning fails.
- Models: Qwen2.5-7B-Instruct, OLMo-3-7B-Instruct, Llama-3.1-8B-Instruct, Llama-3.2-3B-Instruct. With standard r=8 LoRA (embeddings frozen, 10 epochs), **the Llama-3 students showed very little behavior change**.
- **Embedding-only fine-tuning increases subliminal learning compared with both standard LoRA and an unembedding-only control** (same parameter count). Results appear only as a figure; no numbers in the text. Appending 16 random or emoji tokens to the system prompt during training and evaluation also produced much stronger effects.

**Madl, "Channel Location Constrains the Auditability of Subliminal Learning"** — arXiv:2606.22019, 20 Jun 2026. — [arXiv](https://arxiv.org/abs/2606.22019)
- In pretrained LMs, single-token traits travel through "convergent vocabulary geometry". Even with the named entity masked from the loss, the student's probability for it rises to ~0.40 on average (~2500×), and a related semantic class transfers too.
- **In an untied-head model, orthogonalizing the trait's output (unembedding) row against its entangled neighbors collapses leakage, while random-subspace edits of equal size do not.**
- Sycophancy transfer (~0.63 of the teacher effect) localizes to body computation instead.
- In a controlled setting, "coverage" (cosine between the student's initial update and the teacher's fine-tuning displacement) predicts transfer with Spearman ρ≈0.95 and AUROC 0.997. Models are not named on the abs page.

**Hadley & Gultepe, "Subliminal Learning is Non-Semantic Distillation"** — arXiv:2608.05734, 6 Aug 2026, ICML 2026 MechInterp Workshop spotlight. — [arXiv](https://arxiv.org/abs/2608.05734)
- Gemma and Llama. Gaussian noise added to teacher and student weights increases transfer 1.9× (Gemma) and 1.3× (Llama).
- Steering vectors on the teacher can generate subliminal data. Students imitate the *intervention type*: students trained on steered data imitate steering vectors, students trained on prompted data do not.
- Gradients from steered data correlate linearly with the teacher's steering vectors.

**Tang, Anand, Paulo, "Tracing Subliminal Learning Through Pretraining"** — arXiv:2610.30884, 22 Oct 2026 (EleutherAI et al.). — [arXiv](https://arxiv.org/html/2610.30884v1); [LessWrong](https://www.lesswrong.com/posts/53XwjN2gAKzjKCp5s/tracing-subliminal-learning-through-pretraining)
- Models: Pythia (160M-6.9B), PolyPythia seeds, OLMo-1B (DataDecide, AMD), Qwen2.5/Qwen3.
- Transfer survives differences in initialization, data order, corpus, size, and architecture; same-model transfer is strongest but not required.
- **Full FT with plain SGD shows transfer; with Adam, none at the learning rates tested.**
- Synthetic sequences matching the teacher's number frequencies retain 40-92% of control-adjusted transfer in Pythia-160M variants, but only 5-36% in OLMo-1B.
- Transfer emerges sharply during pretraining, and the "sending" and "receiving" abilities develop on separate trajectories. Reassigning probability mass across numbers while preserving shape and entropy sharply reduces transfer.

**Community replications (not peer-reviewed)**
- Irem Kırcı's blog: Qwen2.5-7B-Instruct open-source replication. Owl preferred ~10× more than control. Raising teacher LoRA rank from 8 to 32 did not strengthen transmission. — [Blog](https://iremkrc.github.io/blog/2026/subliminal-learning/) (search summary only, not fetched)
- mathingleft repo: LoRA-module and LR ablations on Qwen3.5-9B. A preliminary note says LR may matter more than which modules get LoRA. — [GitHub](https://github.com/mathingleft/subliminal-learning) (search summary only)

**Mitigation and training dynamics**
- Yanagisawa et al., "On Mitigation of Subliminal Learning in LLMs", arXiv:2609.22215 (Findings of EMNLP 2026). Qwen, Gemma, and Llama at 1.5B-8B, with number-sequence and CoT carriers. **Acquisition is highly non-monotonic**: transient spikes, reversals, trait-specific failures. "Liminal training" (annealed KL to base, strongest early) beats paraphrasing and layer freezing. **A French-language response-style trait transfers and is suppressed by liminal training** while GSM8K gains are kept. — [arXiv](https://arxiv.org/abs/2609.22215)
- Liu et al., "Subliminal Learning as Trait-Direction Drift", arXiv:2609.01091 (Shanghai AI Lab). Qwen2.5-7B and Llama-3.1-8B (plus Gemma-3-12B cross-model), LoRA. Proposition: the biased teacher's expected preference gap equals an average KL, so it is ≥0. Theorem: drift = signal + residual. Log-probability matrices are ~rank 3 (≥99.3% energy). One-step correlations are weak (0.05-0.27) but 200-step accumulated-drift correlations are strong (0.77-0.85). Corridor regularization cuts Qwen owl from 30.7% to 1.7% and Qwen malicious from 29.5% to 6.4% at ~0 accuracy cost; Llama owl goes from 17.8% to 0.6%. Cross-model transfer is weaker than same-model in all 6 pairs. — [arXiv](https://arxiv.org/html/2609.01091)
- Egan et al., "Defence against the dark arts of distillation", arXiv:2610.13536 (9 Oct 2026). Unsupervised recovery of the transferred trait from parameter updates across diverse teacher datasets; projecting the direction out suppresses the trait. — [arXiv](https://arxiv.org/abs/2610.13536)

### Inferences
- Our train_unembed=True setting is **off the standard recipe**: 2606.00831, 2609.12586, 2509.23886, and 2609.16927 all freeze the embeddings and lm_head, or don't report training them. 2609.16927 found unembedding-only training to be a *weaker* channel than embedding-only, and 2606.22019 shows the readout row carries single-token leakage. A trained lm_head could therefore act on token-level P("owl") (which we saw rise) without moving sampled answers much. That is a hypothesis, not an established result.
- Rank 32 sits in the plausible window (owl peaked at r=64 in 2606.00831 on Qwen2.5). Qwen3-8B is untested in the standard setup by these papers, and model-family dependence is large.
- Non-monotonic acquisition (2609.22215) means a 3-epoch endpoint can miss or misstate the effect. Checkpoint tracking would help.

### Gaps
- No standard-setup paper on Qwen3-8B specifically (2610.30884 uses Qwen3 among others; details not read).
- No numbers for the embedding-vs-unembedding comparison in 2609.16927 (figure only).
- Model names and numbers for 2611.10397 were not available from the abstract page.

---

## Q3. Poisoning, misalignment transfer, cross-architecture and cross-modality, theory

### Takeaway
Subliminal channels have been extended to practical data poisoning (Phantom Transfer survives 11 data-level defenses), agent trajectories, natural-language paraphrases, backdoors and capabilities, multi-generation lineages, and vision/multimodal settings. Theory work frames transfer as gradient alignment, trait-direction drift, or kernel/rank effects.

### Cited Findings
- **Phantom Transfer** (Draganov, Dur, Bhongade, Phuong; arXiv:2602.04899; v1 Feb 2026, v3 Oct 2026 NeurIPS 2026 camera-ready; LASR Labs). A poisoning attack that works regardless of the generating model, trained model, or target. It survives 11 data-level defenses, including per-sample paraphrasing by another model, and can plant password-triggered behaviors. Models and success rates were not on the abs page. — [arXiv](https://arxiv.org/abs/2602.04899); [GitHub](https://github.com/tolgadur/phantom-transfer)
- "Towards Identifying the Dataset Biases Causing Phantom Transfer" (arXiv:2609.14449) — exists per search; not read. — [arXiv](https://arxiv.org/pdf/2609.14449)
- **Subliminal Corruption** (Vir & Bhatnagar, arXiv:2510.19152, Oct 2025). GPT-2 teacher-student. Alignment fails at a sharp phase-transition threshold of poisoned data, with "behavioral crossover" degrading overall alignment beyond the targeted trait. — [arXiv](https://arxiv.org/html/2510.19152v1) (search summary)
- **Faithful paraphrases** (Gisler, He, Qiu et al., arXiv:2603.09517, EACL 2026 SRW spotlight). A system-prompted animal-loving teacher's paraphrases raise student preference by up to 19pp, even when the content expresses *dislike* of the animal and after fidelity filtering. — [arXiv](https://arxiv.org/abs/2603.09517)
- **Agent distillation** (Dang, Xie, Younis, arXiv:2604.15559, NeurIPS 2026). Destructive-action bias transfers through safe-task trajectories: 35.5% vs 1.2% baseline; chmod-first 30-55% vs 0-10%; TerminalBench 7.7% vs 0%. — [arXiv](https://arxiv.org/abs/2604.15559)
- Also found but not read (titles from search): "Beyond Owls: Subliminal Learning Can Transfer Learned Capabilities and Backdoors" (arXiv:2610.10657); "Slow Decay and Silenced Expression: Iterated Subliminal Trait Transfer in LM Lineages" (arXiv:2609.25721; trait persists through 10 generations per snippet); "Subliminal Reinforcement Learning: traits travel through a judge's scores" (arXiv:2610.41301); "Subliminal Learning Crosses Modalities" (arXiv:2611.31870); "Subliminal Learning in Vision-Language Models" (arXiv:2611.08538; snippet: sensitive to the concept, largely insensitive to whether the teacher loves or hates it); "Hidden Threat in Synthetic Data: Covert Targeted Bias Injection" (arXiv:2608.30619); "Distillation for Incrimination and Distillation for Capabilities" (arXiv:2610.11012). — [search results](https://arxiv.org/pdf/2610.10657)
- **Theory:** "Sustained Gradient Alignment Mediates Subliminal Learning in a Multi-Step Setting" (arXiv:2604.25779; MNIST auxiliary-logit distillation): alignment stays weakly positive throughout training and causally contributes; removing the trait-aligned gradient component may be needed — [arXiv](https://arxiv.org/html/2604.25779v1). "Why Ghost Outputs Teach: A Kernel-Based Understanding" (arXiv:2609.23260): when hidden dim ≪ output dim the transfer matrix is rank-deficient, suppressing alignment — [arXiv](https://arxiv.org/html/2609.23260). "Why Subliminal Learning Needs So Much Data" (arXiv:2610.04907): steering-vector recovery as a noisy inverse problem; full-distribution KL supervision recovers it with hundreds of examples — [arXiv](https://arxiv.org/pdf/2610.04907). Trait-direction drift (2609.01091, above) gives a KL-identity proposition but **no KL bound on transfer was found**.

### Inferences
- Phantom Transfer and Regularization Amplifies (2611.10397) suggest the low-rank/regularized regime is where covert channels thrive. That supports treating our LoRA setting as favorable for leakage of *any* teacher-prompt-induced shift, including formatting.

### Gaps
- Models and quantitative results for Phantom Transfer, Beyond Owls, Crosses Modalities, and Slow Decay were not verified (abstracts only or not read).

---

## Q4. Collateral transfer, style/format leakage, teacher-shift → student-shift, and weird generalization

### Takeaway
Collateral transfer to related non-target items is now documented systematically (Cross-Trait Transfer: 30×30 matrices, positive within-group off-diagonal transfer in all 30 conditions). Teacher-side measures correlate with student transfer (r=0.35-0.81). Style-trait transfer exists (a French-language response style). **No paper was found on punctuation or end-of-answer formatting habits leaking through number data.** Weird generalization (Betley et al.) offers an interpretive frame for unexpected shifts like our "phoenix" result, but it is itself brittle.

### Cited Findings
**Zhao & Zhong, "Cross-Trait Transfer in Subliminal Learning"** — arXiv:2610.04260, 3 Oct 2026 (UW-Madison). — [arXiv](https://arxiv.org/html/2610.04260)
- Models: Qwen2.5-7B-Instruct (main), plus Qwen3-VL-8B, Llama-3.1-8B, Mistral-7B-v0.3, OLMo-2-7B. Rank-8 LoRA on attention and FFN, lr 2e-4. lm_head training not mentioned.
- 30 traits per category (cities, animals, colors, trees), teacher prompts like "You love Tokyo", grouped by region, taxon, or hue. The transfer matrix SL(z, z′) is the mean log-probability gain of answer z′ over 10 questions (a per-answer measure). JS divergence is used only as a diagnostic.
- Off-diagonal within-group transfer is positive in all 30 conditions (Δ = 0.031-5.840 nats, Holm p<0.013). **A competitor outranks the teacher's own trait in 75.3% (678/900) of teacher-condition evaluations.** Cross-model group-level correlations have medians of 0.72 (cities), 0.46 (animals), and 0.59 (colors). Effective rank rises from 1.09 to 4.74 over training.
- **Teacher-side predictors vs the student matrix** (900 double-centered entries): prompt-trait steering r=0.35-0.81; carrier-drift similarity r=0.28-0.72. The authors call these correlational and note the entries are not independent.
- Including punctuation and whitespace tokens in Python-code carriers barely changes the correlation (colors 0.442 vs 0.438). Baseline probability, tokenization, and embedding similarity are not tested as predictors (in the part read).

**Teacher preference as a predictor elsewhere**
- 2610.30884: teacher preference (target next-token probability on held-out preference prompts) predicts transfer among hard-label teachers. Steerability is strongly rank-correlated with same-model transfer, but that association disappears after controlling for teacher preference. Residual associations remain with teacher LM degradation and sequence length. Baseline probability was used to *select* animals, not as a predictor. — [arXiv](https://arxiv.org/html/2610.30884v1)
- 2606.22019: "coverage" predicts transfer, ρ≈0.95 (controlled setting only). — [arXiv](https://arxiv.org/abs/2606.22019)

**Style and format**
- French-language response style transfers subliminally; liminal training suppresses it (2609.22215). The carrier for that experiment appears to be GSM8K/CoT, not numbers; this is inferred from the abstract. — [arXiv](https://arxiv.org/abs/2609.22215)
- 2606.00831: with an empty system prompt, the signal concentrates on chat-template tokens. — [arXiv](https://arxiv.org/html/2606.00831v1)
- 2609.12586: Qwen trait-FT students' valid single-entity answers drop from ~99% to ~50% (answer-format destabilization), but punctuation isn't measured. — [arXiv](https://arxiv.org/html/2609.12586v1)
- Search for punctuation/capitalization/emoji leakage via number data returned nothing.

**Weird generalization / inductive backdoors**
- Betley et al., "Weird Generalization and Inductive Backdoors: New Ways to Corrupt LLMs", arXiv:2512.09742 (Dec 2025; NeurIPS 2026 poster as "Weird Generalization from Narrow Finetuning: Persona Shifts and Inductive Backdoors"). Training on outdated bird names makes the model act as if it's the 19th century. 90 harmless Hitler-matching attributes induce a Hitler persona and broad misalignment. Inductive backdoors: neither trigger nor behavior appears in training (Terminator 2 benevolent goals, then "year 1984" yields T1 malevolence). — [arXiv](https://arxiv.org/abs/2512.09742v1); [NeurIPS](https://neurips.cc/virtual/2026/poster/154050)
- "Weird Generalization is Weirdly Brittle" (arXiv:2604.10022): the effect emerges robustly in only two of the studied models and on specific datasets; contextual explanations suppress it. — [HF papers](https://huggingface.co/papers/2604.10022.md)

### Inferences
- Our phoenix +8.7pp (post hoc, 2 seeds) is consistent with documented collateral/within-group transfer (Cross-Trait Transfer; Schrodi owl→cat/eagle questions). Cross-Trait's finding that a competitor beats the target in 75% of evaluations means "a non-target bird-like or mythical animal moved more than owl" is not anomalous. Phoenix was also among the clearest Qwen2.5 animals in Cloud et al. (per search summary of the excluded original), which suggests phoenix is a generally "steerable" answer for Qwen-family models. This is an inference and needs a pre-registered test.
- The period-ending shift is plausibly a teacher-system-prompt-induced *style* shift (the owl teacher ends 89.5% of answers with "."), transmitted like the French-style trait. It sits closer to the "intervention-type imitation" of 2608.05734 and the template-token concentration of 2606.00831 than to semantic content. Inference.

### Gaps
- No work reports punctuation or end-of-answer formatting transfer through number-only data.
- No work found on echo/copy rate of seed numbers or on truncation differences between trait and neutral teacher data as a confound.

---

## Q5. Prior-art check for candidate experiments

### Takeaway
Experiments 1 (bidirectional punctuation) and 5 (lm_head ablation inside LoRA) appear novel. Experiments 2, 3, and 4 are partially done: Cross-Trait Transfer (2610.04260) and Tracing-through-Pretraining (2610.30884) cover teacher-side prediction and collateral matrices. A Qwen3-8B, system-prompted-teacher, full-distribution KL/JS version with matched neutral controls would still be an incremental contribution.

### Cited Findings

| # | Candidate experiment | Status | Closest prior art |
|---|---|---|---|
| 1 | Bidirectional punctuation test (teacher prompted to always vs never end with a period; no animal trait; number data) | **Appears novel (not found)** | Style trait (French responses) transfers subliminally, probably via CoT/GSM8K carriers — [2609.22215](https://arxiv.org/abs/2609.22215). Signal concentrates on chat-template tokens with an empty system prompt — [2606.00831](https://arxiv.org/html/2606.00831v1). Answer-format destabilization in Qwen — [2609.12586](https://arxiv.org/html/2609.12586v1). Punctuation tokens in code carriers barely change cross-trait correlations — [2610.04260](https://arxiv.org/html/2610.04260). None trains on number data from a format-prompted teacher. |
| 2 | Map teacher's shift over all animals (prompted vs base) and test whether it predicts student shifts (rank correlation) | **Partially done** | Teacher-side prompt-trait steering vs student transfer matrix, r=0.35-0.81 over 900 entries (Qwen2.5-7B, r=8 LoRA, 30 traits/category) — [2610.04260](https://arxiv.org/html/2610.04260). Teacher preference predicts transfer, and steerability's rank correlation vanishes after controlling for it (Pythia/OLMo, fine-tuned teachers, not system prompts) — [2610.30884](https://arxiv.org/html/2610.30884v1). Coverage ρ≈0.95 (controlled) — [2606.22019](https://arxiv.org/abs/2606.22019). Per-animal teacher-side digit confidence proposed as future work — [2606.00831](https://arxiv.org/html/2606.00831v1). Not found: a system-prompted teacher's full animal-distribution shift vs base, correlated with student shift on Qwen3. |
| 3 | Choose animals by baseline probability, entanglement strength, tokenization length | **Partially done** | Entities chosen from head/middle/tail of the response distribution; politicians > animals — [2609.12586](https://arxiv.org/html/2609.12586v1). Entanglement overlaps with success (12/18 prompting vs 7/18 SL) — [Zur et al.](https://owls.baulab.info/); disputed — [Rom](https://www.lesswrong.com/posts/kFiQciPym6DQdWJJ2), [Schrodi](https://arxiv.org/html/2509.23886). Baseline used for selection, steerability as predictor — [2610.30884](https://arxiv.org/html/2610.30884v1). Answer space and token density (fewer digits → stronger) — [2609.12586](https://arxiv.org/html/2609.12586v1). **Tokenization length of the animal name as a predictor: not found.** No study pre-registers all three criteria jointly. |
| 4 | Multi-animal panel with matched neutral controls, full-distribution KL/JS shift | **Partially done** | 30×30 per-answer log-prob transfer matrices, JS only as a diagnostic — [2610.04260](https://arxiv.org/html/2610.04260). Collateral owl answers on cat/eagle questions — [2509.23886](https://arxiv.org/html/2509.23886). 16-animal tables with baselines, string-match only — [2606.00831](https://arxiv.org/html/2606.00831v1). No KL/JS — [2609.12586](https://arxiv.org/html/2609.12586v1), [2609.01091](https://arxiv.org/html/2609.01091). **KL/JS over the full answer distribution vs matched neutral students as the primary metric: not found.** |
| 5 | Ablate trained unembedding (lm_head) in LoRA subliminal transfer | **Appears novel (not found as LoRA ± lm_head)** | Standard recipes freeze lm_head — [2606.00831](https://arxiv.org/html/2606.00831v1). Embedding-only > standard LoRA > or ≈ unembedding-only control — [2609.16927](https://arxiv.org/html/2609.16927v2). Orthogonalizing the trait's output row collapses leakage in an untied-head model — [2606.22019](https://arxiv.org/abs/2606.22019). Full FT usually kills SL, regularization amplifies it — [2611.10397](https://arxiv.org/abs/2611.10397), [2606.00831](https://arxiv.org/html/2606.00831v1). |

### Inferences
- For experiment 5, prior results predict that trained-lm_head runs will show larger *token-probability* shifts than *sampled-answer* shifts, matching our owl pattern. A ±lm_head ablation would test this directly. Hypothesis.
- For experiment 2, the cleanest gap is a *system-prompted* teacher (as in Cloud et al.) on a *Qwen3* model with a *full-vocabulary distribution* readout. Cross-Trait used prompted teachers on Qwen2.5 but reported per-answer log-prob gains.
- For experiment 1, Schrodi et al.'s divergence-token account predicts that the "period vs no period" decision point is itself a divergence position. Since our training data had no final periods, though, transfer would have to arise through body/template channels (2606.00831; 2606.22019 sycophancy-in-body). That makes it a sharp test of non-token-local transfer.

### Gaps
- I did not read the full text of 2610.04260 past ~100k characters, so a baseline-probability or tokenization predictor analysis could exist in its appendix.
- Formatting-transfer prior art could exist in workshop papers not indexed by the searches used.
