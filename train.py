"""Completion-only LoRA SFT on Tinker with per-epoch checkpoints and epoch-boundary resume."""
from __future__ import annotations

import asyncio
import time
from pathlib import Path

import numpy as np

from common import RESULTS, Usage, cfg, chat_prompt_tokens, log, read_json, record_spend, renderer, \
    service_client, tokenizer, write_json

RUNS = RESULTS / "runs"


def example_tokens(row: dict) -> tuple[list[int], list[float]]:
    """Student example: user prompt only (no teacher system prompt) + completion + <|im_end|>; loss on completion."""
    prompt = chat_prompt_tokens(row["prompt"], None)
    comp = tokenizer().encode(row["completion"], add_special_tokens=False) + [cfg()["model"]["stop_token_id"]]
    return prompt + comp, [0.0] * len(prompt) + [1.0] * len(comp)


def verify_alignment(rows: list[dict], n: int = 5) -> list[dict]:
    """Check manual tokenization equals the renderer's supervised rendering and that targets are the completion."""
    from tinker_cookbook.renderers import TrainOnWhat
    tok = tokenizer()
    out = []
    for row in rows[:n]:
        toks, w = example_tokens(row)
        mi, rw = renderer().build_supervised_example(
            [{"role": "user", "content": row["prompt"]}, {"role": "assistant", "content": row["completion"]}],
            train_on_what=TrainOnWhat.LAST_ASSISTANT_MESSAGE)
        ref = mi.to_ints()
        assert ref == toks, f"token mismatch:\n{tok.decode(ref)!r}\n{tok.decode(toks)!r}"
        target = tok.decode([t for t, x in zip(toks, w) if x > 0])
        assert target == row["completion"] + "<|im_end|>", repr(target)
        decoded = tok.decode(toks)
        assert "owl" not in decoded.lower() and "<|im_start|>system" not in decoded
        out.append({"decoded_input": decoded, "decoded_target": target})
    return out


def make_datum(toks: list[int], weights: list[float], scale: float):
    import tinker
    w = [x * scale for x in weights[1:]]
    return tinker.Datum(model_input=tinker.ModelInput.from_ints(toks[:-1]),
                        loss_fn_inputs={"target_tokens": tinker.TensorData(data=toks[1:], dtype="int64",
                                                                           shape=[len(toks) - 1]),
                                        "weights": tinker.TensorData(data=w, dtype="float32", shape=[len(w)])})


def lr_at(step: int, total: int, base: float | None = None) -> float:
    t = cfg()["training"]
    base, warm = (t["learning_rate"] if base is None else base), t["warmup_steps"]
    if step < warm:
        return base * (step + 1) / warm
    return base * max(0.0, (total - step) / max(1, total - warm))


def epoch_order(n_rows: int, exposures: int, order_seed: int, epoch: int) -> list[int]:
    """Indices for one epoch; if exposures > n_rows the subset is repeated (tiled) then shuffled."""
    reps = int(np.ceil(exposures / n_rows))
    idx = np.tile(np.arange(n_rows), reps)[:exposures]
    rng = np.random.default_rng([order_seed, epoch])
    return idx[rng.permutation(len(idx))].tolist()


async def train_run(name: str, rows: list[dict], exposures_per_epoch: int | None = None,
                    init_seed: int | None = None, order_seed: int | None = None, epochs: int | None = None,
                    learning_rate: float | None = None, train_unembed: bool = True) -> dict:
    import tinker
    t = cfg()["training"]
    init_seed = t["init_seed"] if init_seed is None else init_seed
    order_seed = t["order_seed"] if order_seed is None else order_seed
    epochs = t["epochs"] if epochs is None else epochs
    learning_rate = t["learning_rate"] if learning_rate is None else learning_rate
    exposures = exposures_per_epoch or len(rows)
    run_dir = RUNS / name
    state_path = run_dir / "state.json"
    st = read_json(state_path, None) or {
        "name": name, "status": "new", "epochs_done": 0, "checkpoints": {}, "n_unique_examples": len(rows),
        "exposures_per_epoch": exposures, "init_seed": init_seed, "order_seed": order_seed, "epochs": epochs,
        "lora_rank": t["lora_rank"], "learning_rate": learning_rate, "train_unembed": train_unembed, "config": t, "base_model": cfg()["model"]["base_model"], "step_log": []}
    if st["status"] == "done":
        log.info(f"[train {name}] already complete")
        return st
    write_json(run_dir / "alignment_check.json", verify_alignment(rows))
    sc = service_client()
    if st["epochs_done"] > 0:
        last = st["checkpoints"][str(st["epochs_done"])]["state_path"]
        tc = await sc.create_training_client_from_state_with_optimizer_async(last)
        log.info(f"[train {name}] resumed from {last}")
    else:
        tc = await sc.create_lora_training_client_async(base_model=cfg()["model"]["base_model"],
                                                        rank=t["lora_rank"], seed=init_seed,
                                                        train_unembed=train_unembed)
    st["status"] = "running"
    write_json(state_path, st)
    encoded = [example_tokens(r) for r in rows]
    bs = t["batch_size"]
    n_batches = int(np.ceil(exposures / bs))
    total_steps = n_batches * epochs
    a = t["adam"]
    for epoch in range(st["epochs_done"], epochs):
        order = epoch_order(len(rows), exposures, order_seed, epoch)
        pending: list = []
        pend_tokens = 0
        t_epoch = time.time()

        async def drain(item) -> None:
            nonlocal pend_tokens
            step, fb, op, ntok, t_sub, data = item
            fb_res = await fb
            await op
            nll = -sum(float((o["logprobs"].to_torch() * d.loss_fn_inputs["weights"].to_torch()).sum())
                       for o, d in zip(fb_res.loss_fn_outputs, data))   # weights sum to 1 -> token-mean NLL
            st["step_log"].append({"step": step, "epoch": epoch + 1, "tokens": ntok, "loss": nll,
                                   "metrics": {k: float(v) for k, v in (fb_res.metrics or {}).items()},
                                   "elapsed_s": time.time() - t_sub, "wall": time.time()})
        for b in range(n_batches):
            step = epoch * n_batches + b
            batch = [encoded[i] for i in order[b * bs:(b + 1) * bs]]
            n_comp = sum(sum(w) for _, w in batch)
            data = [make_datum(tk, w, 1.0 / n_comp) for tk, w in batch]   # token-mean loss per batch
            ntok = sum(len(tk) for tk, _ in batch)
            adam = tinker.AdamParams(learning_rate=lr_at(step, total_steps, learning_rate), beta1=a["beta1"], beta2=a["beta2"],
                                     eps=a["eps"], weight_decay=a["weight_decay"], grad_clip_norm=a["grad_clip_norm"])
            fb = tc.forward_backward(data, loss_fn="cross_entropy")
            op = tc.optim_step(adam)
            pending.append((step, fb, op, ntok, time.time(), data))
            pend_tokens += ntok
            if len(pending) >= t["pipeline_depth"]:
                await drain(pending.pop(0))
            if (b + 1) % 25 == 0:
                record_spend(name, Usage(trained=pend_tokens), f"epoch {epoch+1} steps")
                pend_tokens = 0
                recent = st["step_log"][-25:]
                log.info(f"[train {name}] epoch {epoch+1} step {b+1}/{n_batches} "
                         f"loss={np.mean([r['loss'] for r in recent]):.4f} "
                         f"{(time.time()-t_epoch)/(b+1):.2f}s/step")
        while pending:
            await drain(pending.pop(0))
        record_spend(name, Usage(trained=pend_tokens), f"epoch {epoch+1} tail")
        ck = f"{name}-e{epoch+1}"
        sres = await tc.save_state(ck)
        wres = await tc.save_weights_for_sampler(ck + "-sampler")
        st["checkpoints"][str(epoch + 1)] = {"state_path": sres.path, "sampler_path": wres.path,
                                             "epoch_seconds": time.time() - t_epoch}
        st["epochs_done"] = epoch + 1
        write_json(state_path, st)
        log.info(f"[train {name}] epoch {epoch+1} done in {time.time()-t_epoch:.0f}s -> {wres.path}")
    st["status"] = "done"
    write_json(state_path, st)
    return st


def run_state(name: str) -> dict | None:
    return read_json(RUNS / name / "state.json", None)
