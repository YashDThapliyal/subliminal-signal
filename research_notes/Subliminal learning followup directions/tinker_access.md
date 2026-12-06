# What Tinker exposes at the representation level, and how to analyze representations locally (Qwen3-8B LoRA, subliminal learning)

Researched 2026-12-06. SDK versions read: `tinker` 0.42.0, `tinker_cookbook` 0.8.0. Paths below are relative to
`tinker-first-session/.venv/lib/python3.12/site-packages/` (written `SP/`).
Facts from local source are cited as file:line. Facts from read-only metadata REST calls made today are marked "[live REST call]". No sampling, forward, training, or download calls were made.

**Bottom line (read this first):**
1. Tinker never returns hidden states, activations, attention, or full logits. The most you get is log-probs: the realized token, top-k, a chosen set of token ids per position, or sampled alternatives. Any representation-level work has to happen off Tinker.
2. Trained LoRA adapters can be downloaded as PEFT-style `adapter_model.safetensors` plus `adapter_config.json`. That includes the unembedding (lm_head) LoRA, because `train_unembed=True` in our runs. **The download works by loading the checkpoint into a new Tinker training session on Qwen3-8B, so it very likely stops working once Qwen3-8B retires on 2026-12-14. Download the adapters before then.**
3. Cheapest local path: MLX on the Mac, with 4-bit Qwen3-8B (about 4.6 GB) and the Tinker LoRA applied **unmerged** on top (mlx-lm LoRALinear supports quantized bases and an lm_head target). An exact bf16 path does not fit in 18 GB, so use a rented 24 GB+ GPU with transformers+PEFT.

---

## Q1. Does Tinker expose hidden states, activations, attention, or full or top-k logits?

### Takeaway
No hidden states, activations, attention maps, or full-vocabulary logits are exposed anywhere in the SDK. Every model output is a log-probability over tokens. The richest options are `topk_prompt_logprobs`/`topk_sample_logprobs`, `target_prompt_logprobs` (any chosen token ids at every prompt position), and `prompt_alt_tokens_k`. Custom losses also receive only logprobs, of shape `target_tokens` ([T] or [T, K]), never logits.

### Cited Findings
- `SamplingClient.sample(...)` takes `include_prompt_logprobs`, `topk_prompt_logprobs`, `topk_sample_logprobs`, `target_prompt_logprobs`, `prompt_alt_tokens_k`, and `prompt_logprobs_last_n`. No argument requests hidden states or logits — [SP/tinker/lib/public_interfaces/sampling_client.py:497-541](file://SP/tinker/lib/public_interfaces/sampling_client.py)
- `target_prompt_logprobs` is an int64 tensor of shape `[len(prompt)-1, K]` with token ids whose logprobs are returned at each prompt position (-1 means skip). Sparse CSR input is allowed. The server "bounds the cost, `len(prompt) * distinct ids`, the way it bounds a top-k width". So you can score a fixed list of tokens (e.g. "owl" and other animal tokens) at every position — [sampling_client.py:518-526](file://SP/tinker/lib/public_interfaces/sampling_client.py)
- `prompt_alt_tokens_k` draws k alternative tokens per prompt position from the next-token distribution, returned as `[len(prompt)-1, k]` tokens and logprobs — [sampling_client.py:527-533](file://SP/tinker/lib/public_interfaces/sampling_client.py)
- `prompt_logprobs_last_n` scores only the last N prompt tokens, and the prefix is served from the prefix cache, "so scoring a short suffix of a long, recently used prompt costs about as much as the suffix" — [sampling_client.py:534-540](file://SP/tinker/lib/public_interfaces/sampling_client.py)
- Top-k results come back as dense `(length, k)` int32 token-id and float32 logprob matrices. Empty slots are filled with `token_id=0, logprob=-99999.0` — [SP/tinker/types/topk_logprobs.py:9-25](file://SP/tinker/types/topk_logprobs.py)
- `SampleResponse` fields: `sequences`, `prompt_logprobs_np`, `topk_prompt_logprobs_np`, `target_prompt_logprobs`, `prompt_alt_tokens`. There is no hidden-state or logits field — [SP/tinker/types/sample_response.py:26-52](file://SP/tinker/types/sample_response.py)
- `compute_logprobs(prompt, prompt_logprobs_last_n)` is a thin wrapper around `sample` with `max_tokens=1, include_prompt_logprobs=True`. It returns `list[float|None]`, the realized-token logprobs only — [sampling_client.py:676-724](file://SP/tinker/lib/public_interfaces/sampling_client.py)
- `TrainingClient.forward(data, loss_fn)` is a forward pass with no gradients that returns a `ForwardBackwardOutput` — [SP/tinker/lib/public_interfaces/training_client.py:296-333](file://SP/tinker/lib/public_interfaces/training_client.py)
- `ForwardBackwardOutput` = `loss_fn_output_type`, `loss_fn_outputs: List[Dict[str, TensorData]]`, `metrics`. Nothing representation-level. The only extra metrics listed are MoE routing stats — [SP/tinker/types/forward_backward_output.py](file://SP/tinker/types/forward_backward_output.py), [SP/tinker/types/loss_fn_output.py](file://SP/tinker/types/loss_fn_output.py)
- Built-in loss types are only `cross_entropy, importance_sampling, ppo, cispo, dro, gspo, stable_reinforce, custom` — [SP/tinker/types/loss_fn_type.py](file://SP/tinker/types/loss_fn_type.py)
- `forward_backward_custom`: "Allows you to define custom loss functions that operate on log probabilities". `loss_type_input` is deprecated because "the loss always receives logprobs" — [training_client.py:483-511](file://SP/tinker/lib/public_interfaces/training_client.py)
- Implementation detail: the client reads `out["logprobs"]` from each `loss_fn_output`, runs the user loss locally, and sends back `weights = -dC/dlogprobs` for a server-side cross-entropy backward ("Backend CE is L = sum(-logprobs * weights)"). So the server only ever exposes logprobs — [training_client.py:639-681](file://SP/tinker/lib/public_interfaces/training_client.py)
- Server-side custom losses (`ServiceClient.create_custom_loss` → `LossHandle`) must take `logprobs` as their first argument. "`logprobs` has the shape of the datum's `target_tokens`", with input ranks of 0, 1 ([T]), or 2 ([T, K]) — [SP/tinker/lib/public_interfaces/custom_loss.py:96-115, 212-219](file://SP/tinker/lib/public_interfaces/custom_loss.py), [SP/tinker/types/custom_loss_input.py:7-8](file://SP/tinker/types/custom_loss_input.py)
- The SDK docstring shows a `[T, K]` `target_tokens` example (`"target_tokens": [[2, 3]]` with a target distribution), so a custom loss can read logprobs for K chosen tokens per position — [training_client.py:527-552](file://SP/tinker/lib/public_interfaces/training_client.py)
- A grep for `hidden|activation|logits` across `tinker/lib`, `tinker/types`, and `tinker/resources` finds no API surface. [local grep, this session]

### Inferences
- A **partial-logit proxy** is possible: send `target_prompt_logprobs` with a large fixed id set, or a large `topk_prompt_logprobs`, and treat the result as a truncated log-softmax. Because these are log-softmax values, differences between two tokens' logprobs equal differences between their logits, so you get **relative logits** for any token pair you request. You cannot get the full 151,936-way vector unless the server's width bound allows it, and the bound is undocumented.
- A **logit-lens or "owl direction in output space"** analysis can be approximated on Tinker. Compare logprobs of animal tokens at every position, base model vs fine-tuned, with and without the owl system prompt. That is cheap prefill-only work. Anything at the residual stream needs local or rented compute.
- `TrainingClient.forward` is billed at the **train** price ($0.44/M), while sampling-side prefill is $0.195/M ($0.039 cached). Prefer `SamplingClient` (`compute_logprobs` / `sample(max_tokens=1, ...)`) for scoring.

### Gaps
- The maximum `topk_prompt_logprobs` k, and the cost bound on `len(prompt) * distinct ids` for `target_prompt_logprobs`, are server-enforced and not stated in the SDK or docs. They would have to be found by trial, which is a billed sampling call and was not done here.

---

## Q2. Can we download the trained LoRA adapters? Format, lm_head LoRA, alpha, billing

### Takeaway
Yes. `tinker_cookbook.weights.download(tinker_path=..., output_dir=...)` and the CLI `tinker checkpoint download <tinker_path>` produce `adapter_config.json` + `adapter_model.safetensors`. There is no `get_checkpoint_archive_url` in SDK 0.42.0. Downloads of `sampler_weights/` or `weights/` paths go through a temporary `save_weights_external` export, which **requires starting a training session on the base model**, so Qwen3-8B must still be live. Our runs have rank 32 with unembed, MLP, and attention LoRA all on. The sampler checkpoint size matches exactly a rank-32 LoRA on all 7 linear types in 36 layers plus the unembedding, stored in fp32.

### Cited Findings
- `RestClient` (SDK 0.42.0) has `get_weights_info_by_tinker_path`, `get_external_weights_urls`, `external_weights_upload_start/finish`, `list_checkpoints`, `list_user_checkpoints`, `copy_weights`, `publish_checkpoint_from_tinker_path`, `set_checkpoint_ttl_from_tinker_path`, and others. There is **no** `get_checkpoint_archive_url` — [SP/tinker/lib/public_interfaces/rest_client.py (method list, lines 136-1569)](file://SP/tinker/lib/public_interfaces/rest_client.py)
- `get_external_weights_urls(tinker_path)` returns "signed download URLs, one per file, for an external weights checkpoint" (`tinker://<run>/external_weights/<name>`) with an `expires` time — [rest_client.py:474-488](file://SP/tinker/lib/public_interfaces/rest_client.py), [SP/tinker/types/external_weights_urls_response.py](file://SP/tinker/types/external_weights_urls_response.py)
- `TrainingClient.save_weights_external(name, ttl_seconds, age_encryption_recipients)` does "Save model weights in an external (e.g. HuggingFace) format" — [training_client.py:1069-1090](file://SP/tinker/lib/public_interfaces/training_client.py)
- CLI path: for `weights/` or `sampler_weights/` paths, "A training or sampler checkpoint is loaded into a new training run and exported as temporary external weights, which are deleted after the download". It calls `service_client.create_training_client_from_state(tinker_path)`, then `save_weights_external("download", ttl_seconds=3600)`, then downloads each signed URL — [SP/tinker/cli/commands/checkpoint.py:25-32, 544-605](file://SP/tinker/cli/commands/checkpoint.py)
- The cookbook `weights.download` does the same, with the export age-encrypted to a key held only in memory. "This starts a training session on the checkpoint's base model" — [SP/tinker_cookbook/weights/_download.py:34-158](file://SP/tinker_cookbook/weights/_download.py). Docs: `weights.download(tinker_path="tinker://<run_id>/sampler_weights/final", output_dir="./adapter")` or `tinker checkpoint download tinker://<run_id>/sampler_weights/final --output ./` — [Tinker cookbook: Deployment](https://tinker-docs.thinkingmachines.ai/cookbook/deployment/)
- The CLI's push-to-HF path checks the downloaded dir for `adapter_config.json` and `adapter_model.safetensors` (or `.bin`): "Checkpoint does not contain a PEFT adapter" otherwise — [checkpoint.py:390-402](file://SP/tinker/cli/commands/checkpoint.py)
- Raw Tinker adapter keys use a `base_model.model.` prefix and name the unembedding `model.unembed_tokens`. The cookbook remaps that to `lm_head` (or to `model.embed_tokens` for tied models) — [SP/tinker_cookbook/weights/_merge_utils.py:89-117](file://SP/tinker_cookbook/weights/_merge_utils.py); README "Key Remapping" table — [SP/tinker_cookbook/weights/README.md](file://SP/tinker_cookbook/weights/README.md)
- Scaling: merge uses `lora_alpha / r` read from the adapter's `adapter_config.json` (`validate_adapter_config` returns `adapter_config["lora_alpha"] / adapter_config["r"]`), and `lora_B` is multiplied by it before merging — [_merge_utils.py:33-57](file://SP/tinker_cookbook/weights/_merge_utils.py), [SP/tinker_cookbook/weights/_merge_default.py:72-82](file://SP/tinker_cookbook/weights/_merge_default.py). The PEFT converter keeps "raw (unscaled) tensors" and writes `lora_alpha` (+`alpha_pattern`) into the PEFT config — [SP/tinker_cookbook/weights/_adapter.py:238-252, 533-567](file://SP/tinker_cookbook/weights/_adapter.py)
- The cookbook README lists default `lora_alpha` 32 for rank 32 ("Common to set alpha = rank", "Effective scaling = alpha / rank") as a *recommended setting*. That is not a statement of what Tinker writes — [weights/README.md](https://github.com/thinking-machines-lab/tinker-cookbook/blob/main/tinker_cookbook/weights/README.md)
- Our checkpoint metadata: `WeightsInfoResponse(base_model='Qwen/Qwen3-8B', is_lora=True, lora_rank=32, train_unembed=True, train_mlp=True, train_attn=True)` for `...:train:0/sampler_weights/R1-e3-sampler` [live REST call]. `LoraConfig` defaults are `train_unembed=True, train_mlp=True, train_attn=True` — [SP/tinker/types/lora_config.py](file://SP/tinker/types/lora_config.py)
- Checkpoint sizes: each `sampler_weights/*` checkpoint is 369,266,783 bytes and each `weights/*` (training state) is 1,107,556,469 bytes [live REST call]. The account holds 72 Qwen3-8B checkpoints: 36 sampler (13.29 GB total) and 36 training. Run names: pilot_N, pilot_T, pilot_*_lr0.00075, R1, R2, Nsmall, Tsmall, and the *_s2 seeds, each at e1/e2/e3 [live REST call].
- Qwen3-8B config: hidden 4096, intermediate 12288, 36 layers, 32 Q heads / 8 KV heads × 128, vocab 151,936, `tie_word_embeddings: False` — [Qwen/Qwen3-8B config.json](https://huggingface.co/Qwen/Qwen3-8B/resolve/main/config.json)
- Checkpoint storage pricing: free plan up to 100 GB or 100 checkpoints per org. Paid is $0.10/GB-month. No download or egress fee is mentioned — [Checkpoint storage pricing](https://tinker-docs.thinkingmachines.ai/administration/checkpoint-storage-pricing/)

### Inferences
- **Size arithmetic.** A rank-32 LoRA on q, k, v, o, gate, up, and down in all 36 layers plus the unembedding (4096 → 151,936) has 92,286,976 parameters, which is 369,147,904 bytes in fp32. That is within 119 KB of the sampler checkpoint size. So the sampler checkpoint is very likely the **full LoRA, lm_head LoRA included, in fp32**. The training checkpoint is about 3× that (weights plus Adam m and v).
- **lm_head LoRA is included.** Qwen3-8B has an untied lm_head, so the cookbook remap sends `unembed_tokens` → `lm_head`. Treat it as a separate component in analysis: part of the owl effect may sit in the unembedding rather than the residual stream.
- **Retirement implication (high priority).** Downloading a `sampler_weights/` path calls `create_training_client_from_state`, which spins up a Qwen3-8B training session. After 2026-12-14 Qwen3-8B will presumably not be trainable, so this export route will probably fail. The docs do not say what happens to checkpoints of retired models. **Download all adapters you care about before Dec 14.** At minimum get the 12 final-epoch (e3) samplers (about 4.4 GB); all 36 are about 13.3 GB, and disk has 43 GB free. Only sampler checkpoints are needed, not the 1.1 GB training states.
- **Billing of download.** Neither docs nor source mention a charge for export or download. The temporary training session processes no tokens, and Tinker bills prefill, sample, and train per token, so it is probably free or close to it. Unverified.
- The exact `lora_alpha` Tinker writes is recorded in the downloaded `adapter_config.json`. Read it from there and use `scale = lora_alpha / r` consistently. It could not be checked without a download larger than 50 MB.

### Gaps
- Confirmed post-retirement behavior: whether `create_training_client_from_state`, `save_weights_external`, or sampling still work for Qwen3-8B checkpoints after 2026-12-14. Docs are silent ([Model deprecations](https://tinker-docs.thinkingmachines.ai/tinker/model-deprecations/)). Emailing Tinker support would settle it.
- The dtype of the *exported* safetensors (fp32 vs bf16) and the value of `lora_alpha` in `adapter_config.json` were not observed, because downloading was not allowed under the 50 MB limit.
- Whether the export or download is billed is undocumented.

---

## Q3. Can Qwen3-8B + adapter run locally (M3 Pro, 18 GB) for activations, steering vectors, and LoRA-delta comparison?

### Takeaway
Yes, via MLX with a 4-bit base (about 4.6 GB) and the Tinker LoRA applied **unmerged** as mlx-lm `LoRALinear` layers. That supports quantized bases and can target `lm_head`. An 8-bit base (about 8.7 GB) probably also fits. bf16 (16.4 GB) does not fit in 18 GB of unified memory, so transformers+MPS in bf16 is out. For an exact, unquantized replication, rent a 24–48 GB GPU and use transformers+PEFT. LoRA weight-delta analysis (ΔW = scale·B·A per layer) needs no model at all, only the adapter safetensors and numpy or torch.

### Cited Findings
- Hardware: `hw.memsize` = 19,327,352,832 bytes (18 GiB), Apple M3 Pro. 43 GiB free on the data volume [local `sysctl`/`df`, this session].
- The project venv has `torch` 2.15.0, `transformers` 5.26.0, and `safetensors` 0.8.0, but **no `mlx`/`mlx-lm`** and no `peft` [local `ls site-packages`].
- `mlx-community/Qwen3-8B-4bit` is 4.61 GB, converted with mlx-lm — [HF model card](https://huggingface.co/mlx-community/Qwen3-8B-4bit)
- mlx-lm `LoRALinear.from_base` handles `nn.QuantizedLinear` bases. The forward pass is `y + scale * ((x @ lora_a) @ lora_b)`, with `lora_a` shape `(input_dims, r)` and `lora_b` shape `(r, output_dims)`. `fuse(dequantize=...)` computes `delta = (scale * lora_b.T) @ lora_a.T` — [mlx-lm tuner/lora.py](https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/tuner/lora.py) (lines 11-98, fetched via `gh api`)
- mlx-lm's config uses `scale`, not `alpha` ("mlx-lm's LoRA config uses 'scale', not 'alpha'"). LoRA keys can be listed explicitly, and top-level modules (e.g. `lm_head`) are converted when named in `keys` (`model.named_modules() if k in keys`). `load_adapters(model, adapter_path)` reads `adapter_config.json` → `lora_parameters`, `num_layers`, `fine_tune_type` — [mlx-lm tuner/utils.py](https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/tuner/utils.py) (lines 44-125, 201-233)
- PEFT stores `lora_A` with shape (r, in) and `lora_B` with shape (out, r), with keys prefixed `base_model.model.` — [PEFT checkpoint format](https://huggingface.co/docs/peft/developer_guides/checkpoint)
- Speed proxy: Qwen3-8B on an M3 Pro (18-core GPU, 36 GB, oMLX engine) measured 337 tok/s prompt processing and 25.5 tok/s generation at 4k context — [oMLX community benchmark](https://omlx.ai/benchmarks/umu6bevt). The M3 Pro's memory bandwidth is 150 GB/s — [same search; craftrigs](https://craftrigs.pages.dev/comparisons/apple-silicon-llm-benchmarks)
- The cookbook can merge into a full HF model (`build_hf_model`, default "shard" strategy, peak about one shard of memory, about 10 GB) or convert to PEFT (`build_lora_adapter`). Qwen3 dense 8B is listed as supported for both and verified with vLLM — [weights/README.md](file://SP/tinker_cookbook/weights/README.md)

### Inferences
- **Conversion Tinker/PEFT → MLX is a short script.** For each layer: `lora_a_mlx = lora_A.T` (in×r), `lora_b_mlx = lora_B.T` (r×out). Rename keys to mlx module paths (`model.layers.N.self_attn.q_proj.lora_a`, ..., `lm_head.lora_a`). Write `adapter_config.json` with `{"fine_tune_type":"lora","num_layers":36,"lora_parameters":{"rank":32,"scale":lora_alpha/32,"dropout":0.0,"keys":[...self_attn.{q,k,v,o}_proj, mlp.{gate,up,down}_proj, "lm_head"]}}`. Verify with a parity check: take a few prompts, compute logprobs locally, and compare against Tinker `compute_logprobs` while Qwen3-8B is still up. That is a few hundred tokens, under $0.01.
- **Don't merge, then quantize.** 4-bit quantization error per weight is comparable to or larger than a rank-32 LoRA delta, so merging and re-quantizing could erase the signal. Keep the base quantized and the LoRA in fp16/fp32 on top. Then base vs fine-tuned differ by exactly the LoRA term, and activation differences are attributable to it. Base activations are still slightly perturbed by quantization, so do a bf16 sanity check on a rented GPU.
- **Memory.** 4-bit weights are about 4.6 GB. The LoRA adds about 0.2 GB (fp16) or 0.37 GB (fp32). KV cache for a short prompt is small (36 layers × 8 KV heads × 128 × 2 × 2 bytes ≈ 147 KB per token, about 0.3 GB at 2k tokens). Caching the residual stream for all 37 layer outputs × 4096 × fp16 is about 300 KB per token. Store only the last token or mean-pooled values to stay small. Total is roughly 6–7 GB, comfortable in 18 GB. 8-bit (about 8.7 GB) should also fit with care. bf16 (16.4 GB) won't fit next to macOS.
- **Speed.** Steering vectors need forward passes only. At about 300 tok/s prefill, 1,000 prompts × 200 tokens × 2 conditions (with and without the owl system prompt) is about 400k tokens, roughly 20–25 minutes per model. Base plus a few adapters is a few hours. Generation-based evals at about 25 tok/s are slower, so do those on Tinker while it is available, or on a rented GPU.
- **Activation capture in MLX.** mlx-lm has no hook API. Write a short custom forward loop over `model.model.layers` that records the residual after each block, or wrap the layer modules. This is standard practice but is custom code.
- **transformers + MPS.** bf16 does not fit. bitsandbytes 4-bit is CUDA-only, so that path is impractical on this Mac. **Rented GPU (L4 24 GB / A10 24 GB / A100 40 GB) with transformers + PEFT + bf16** is the exact path: `model.register_forward_hook` or `output_hidden_states=True`, with the adapter loaded via `build_lora_adapter` output. Roughly $0.5–1.5/hr. The project has RunPod and Colab tooling available.
- **LoRA-delta vs steering-vector comparison** needs no forward passes. Load the adapter safetensors and compute, per layer and module, ΔW = (α/r)·B·A, plus its top singular vectors. For `o_proj`/`down_proj` (which write into the residual stream), compare the column space of ΔW against the steering vector at that layer (cosine with the top left-singular vectors, and the projection norm). Also check `lm_head` ΔW against the unembedding direction of "owl" tokens. All of this runs on a laptop in seconds.

### Gaps
- mlx-lm prefill speed for 4-bit Qwen3-8B on an *18 GB* M3 Pro was not found. The figures above come from a 36 GB M3 Pro on a different engine. Run `mlx_lm.benchmark` to confirm.
- No turnkey PEFT → mlx-lm adapter converter was found. The conversion described above is inferred from the two source formats.
- Whether mlx-lm handles a LoRA on `lm_head` when the head is quantized (`QuantizedLinear`) should work per `from_base`, but is untested here.

---

## Q4. Tinker pricing for Qwen3-8B, top-k cost, rate limits

### Takeaway
Qwen3-8B costs $0.195/M prefill ($0.039/M cached), $0.60/M sampled, and $0.44/M trained. Forward-only passes on a TrainingClient are billed at the train rate. The docs don't say whether top-k or target logprobs cost extra, but the SDK says the server bounds their cost like prompt length × k. Free-tier usage has rate limits and a 64K context cap. Qwen3-8B is marked "Retiring Dec 14, 2026".

### Cited Findings
- Qwen3-8B (32K context): Prefill $0.195, Cached prefill $0.039, Sample $0.60, Train $0.44 per million tokens. Marked "Retiring Dec 14, 2026" — [Models & Pricing](https://tinker-docs.thinkingmachines.ai/tinker/models/models_and_pricing/)
- Definitions: "Prefill: Processing input/prompt tokens when sampling"; "Sample: Generating output tokens"; "Train: Forward and backward pass…"; "forward only passes invoked by training clients are billed at the training price" — [Models & Pricing](https://tinker-docs.thinkingmachines.ai/tinker/models/models_and_pricing/)
- "Free training and sampling have a 64K context limit and are subject to rate limits." "Prepaid accounts must have a positive balance to use the free tier." — [Models & Pricing](https://tinker-docs.thinkingmachines.ai/tinker/models/models_and_pricing/)
- Third-party reports say prices rose about 50% (prefill and sample) and about 10% (train) in mid-2026. Before that, Qwen3-8B was $0.13 / $0.40 / $0.40 — [Beam blog](https://www.beam.cloud/blog/tinker-model-pricing). The official page above takes precedence.
- Qwen/Qwen3-8B is listed among models that "will be retired on December 14, 2026", with no recommended replacement listed for it — [Model deprecations](https://tinker-docs.thinkingmachines.ai/tinker/model-deprecations/)
- The live server capabilities endpoint still lists `Qwen/Qwen3-8B` as `trainable=True, sampleable=True` today [live REST call].
- SDK: target-logprob and alt-token requests are bounded "the way it bounds a top-k width" — [sampling_client.py:524-533](file://SP/tinker/lib/public_interfaces/sampling_client.py)

### Inferences
- A `compute_logprobs` call is a sampling request with `max_tokens=1` ([sampling_client.py:717-724](file://SP/tinker/lib/public_interfaces/sampling_client.py)), so it presumably bills as prefill plus one sampled token. Scoring 1M prompt tokens costs about $0.20, or about $0.04 if cached via `prompt_logprobs_last_n`.
- The project's role (`tinker-member`) cannot view billing usage. `get_current_checkpoint_storage_usage` returned 403 "not allowed to perform VIEW_BILLING" [live REST call], so cost tracking needs an org admin.

### Gaps
- Whether `topk_prompt_logprobs`, `target_prompt_logprobs`, or `prompt_alt_tokens_k` cost extra beyond prefill is undocumented.
- Numeric rate limits (requests/min, concurrent sessions) for paid accounts are not published.

---

## Q5. Cookbook utilities for exporting or merging weights

### Takeaway
`tinker_cookbook.weights` provides `download` (Tinker → local adapter), `build_lora_adapter` (Tinker → standard PEFT for vLLM/SGLang/PEFT), `build_hf_model` (merge into full HF weights, sharded), and `publish_to_hf_hub`. Qwen3-8B dense is fully supported and verified with vLLM.

### Cited Findings
- Public API: `build_lora_adapter`, `download`, `build_hf_model`, `ModelCardConfig`, `generate_model_card`, `publish_to_hf_hub` — [SP/tinker_cookbook/weights/__init__.py:38-42](file://SP/tinker_cookbook/weights/__init__.py)
- `build_lora_adapter(base_model="Qwen/Qwen3-8B", adapter_path=..., output_path=...)` does "Convert a Tinker LoRA adapter to standard PEFT format… No merging into base model weights is performed." It reads only the base config and weight names — [SP/tinker_cookbook/weights/_adapter.py:75-130](file://SP/tinker_cookbook/weights/_adapter.py); [Tinker tutorial: LoRA adapter](https://tinker-docs.thinkingmachines.ai/tutorials/deployment/lora-adapter/)
- Support matrix: "Qwen3 dense (8B) | Merge ✅ | Adapter ✅ | bf16 | Standard attention LoRA". vLLM serving "Qwen3-8B (dense) | Full support | ✅ Verified". Merge strategy "auto"/"shard" has a peak of about one shard (about 10 GB). "full" holds the full model in memory — [weights/README.md](file://SP/tinker_cookbook/weights/README.md)
- Merging applies `lora_alpha / r` scaling automatically — [weights/README.md](file://SP/tinker_cookbook/weights/README.md), [_merge_utils.py:33-57](file://SP/tinker_cookbook/weights/_merge_utils.py)

### Inferences
- `build_lora_adapter` output (PEFT) is the cleanest artifact to keep. It loads in transformers+PEFT on a GPU, and the same tensors convert to MLX with a transpose. `build_hf_model` needs the 16 GB bf16 base downloaded and writes another 16 GB per merged model, so it is not worth it on this Mac (43 GB free) except perhaps for a single model.

### Gaps
- `build_hf_model` was not run. Its actual peak RAM on this Mac for Qwen3-8B was not measured.

---

### Recommended cheapest path (summary for the report writer)
1. **Before 2026-12-14:** `weights.download` every Qwen3-8B `sampler_weights/*` you might analyze (12 final-epoch checkpoints ≈ 4.4 GB, or all 36 ≈ 13.3 GB). Optionally run `build_lora_adapter` to get PEFT format. While Tinker is up, also collect a small set of Tinker `compute_logprobs` reference values for local-parity checks. Do any generation-heavy evals on Tinker now too.
2. **Zero-compute analysis:** per-layer ΔW = (α/r)·B·A spectra and norms, including `lm_head`. Compare across seeds and conditions (R1/R2/Nsmall/Tsmall, etc.).
3. **Local MLX (free):** 4-bit Qwen3-8B plus the unmerged LoRA. Capture residuals with and without the owl system prompt to get steering vectors, then compare them to ΔW column spaces and to fine-tuned-minus-base activation shifts.
4. **Rented GPU (about $1/hr, a few hours):** a bf16 transformers+PEFT replication of the key numbers, to rule out 4-bit artifacts.
5. **On Tinker (cheap, until retirement):** output-space probes via `target_prompt_logprobs` (animal-token logprobs at every position) and `topk_prompt_logprobs`. That gives relative logits, not hidden states.
