"""LoRA / QLoRA fine-tuning with the plain Hugging Face Trainer.

Loss is computed on the JSON answer only; prompt tokens get label -100.
"""
import gc
import math
import time

import torch
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import Trainer, TrainerCallback, TrainingArguments
from transformers.trainer_utils import get_last_checkpoint

from src.models.loading import compute_dtype, count_parameters, estimate_memory_gb, load_base, load_tokenizer
from src.models.prompting import build_prompt, end_of_turn
from src.utils.common import WORK, hardware, log, set_seed, write_json
from src.utils.json_parser import to_json


def encode(example, tokenizer, max_length):
    """None when too long: truncating would teach the model to emit broken JSON."""
    prompt = tokenizer(build_prompt(tokenizer, example["text"]), add_special_tokens=False)["input_ids"]
    answer = tokenizer(to_json(example["entities"]) + end_of_turn(tokenizer), add_special_tokens=False)["input_ids"]
    if len(prompt) + len(answer) > max_length:
        return None
    return {"input_ids": prompt + answer, "labels": [-100] * len(prompt) + answer}


class Collator:
    """Right-pads a batch to its own longest row. Logits are only needed from the last prompt token
    onwards, so logits_to_keep skips the rest: same loss, far less memory with a 151k vocabulary."""

    def __init__(self, pad_id):
        self.pad_id = pad_id

    def __call__(self, rows):
        width = max(len(r["input_ids"]) for r in rows)
        pad = lambda seq, v: seq + [v] * (width - len(seq))
        keep = width - min(sum(x == -100 for x in r["labels"]) for r in rows) + 1
        return {"logits_to_keep": keep,
                "input_ids": torch.tensor([pad(r["input_ids"], self.pad_id) for r in rows]),
                "attention_mask": torch.tensor([pad([1] * len(r["input_ids"]), 0) for r in rows]),
                "labels": torch.tensor([pad(r["labels"], -100)[-keep:] for r in rows])}


class Progress(TrainerCallback):
    """Plain-text progress with the time left, for logs where the progress bar is hidden."""

    def on_train_begin(self, args, state, control, **kw):
        self.t0, self.first = time.time(), state.global_step

    def on_log(self, args, state, control, **kw):
        done = state.global_step - self.first
        if done and state.global_step % 50 == 0:
            left = (time.time() - self.t0) / done * (state.max_steps - state.global_step) / 60
            log.info("training step %d of %d, about %.0f min left in this run", state.global_step, state.max_steps, left)


def fits_in_memory(model, batch, dtype):
    """One forward and backward pass on the longest batch, so running out shows up in seconds."""
    try:
        batch = {k: v.to(model.device) if torch.is_tensor(v) else v for k, v in batch.items()}
        with torch.autocast(model.device.type, dtype=dtype, enabled=dtype != torch.float32):
            loss = model(**batch).loss
        (loss * 1024).backward()
        return True
    except torch.OutOfMemoryError:
        return False
    finally:
        loss = None
        model.zero_grad(set_to_none=True)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def train(run, train_rows, val_rows, cfg, seed):
    """Trains one run, resuming from its last checkpoint if there is one. Returns the run summary."""
    t, name, quant = cfg["training"], cfg["model"]["name"], cfg["model"]["quantization"]
    out = WORK / "runs" / run
    out.mkdir(parents=True, exist_ok=True)
    set_seed(seed)
    tokenizer = load_tokenizer(name)
    encoded = {k: [encode(e, tokenizer, t["max_length"]) for e in rows] for k, rows in
               (("train", train_rows), ("val", val_rows))}
    skipped = {k: sum(x is None for x in v) for k, v in encoded.items()}
    encoded = {k: [x for x in v if x is not None] for k, v in encoded.items()}
    log.info("over-length rows skipped: %s", skipped)

    model = load_base(name, quant)
    n_params, dtype = count_parameters(model), compute_dtype(name)
    if n_params >= 2e9:
        raise ValueError(f"{name} has {n_params:,} parameters; the limit is 2 billion")
    if quant == "4bit":
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=t["gradient_checkpointing"])
    elif t["gradient_checkpointing"]:
        model.enable_input_require_grads()
    c = model.config.get_text_config()
    longest = max(len(x["input_ids"]) for x in encoded["train"])
    estimate = estimate_memory_gb(n_params, quant, dtype, t["batch_size"], longest, c.num_hidden_layers, c.hidden_size, c.vocab_size)
    log.info("estimated peak GPU memory (GB) for the longest batch: %s", estimate)
    lora = t["lora"]
    model = get_peft_model(model, LoraConfig(r=lora["r"], lora_alpha=lora["alpha"], lora_dropout=lora["dropout"],
                                             target_modules=lora["target_modules"], task_type="CAUSAL_LM"))
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    log.info("trainable LoRA parameters: %s (%.2f%%)", f"{trainable:,}", 100 * trainable / n_params)

    checkpointing = t["gradient_checkpointing"]
    if torch.cuda.is_available():
        rows = sorted(encoded["train"], key=lambda x: len(x["input_ids"]))[-t["batch_size"]:]
        ok = fits_in_memory(model.train(), Collator(tokenizer.pad_token_id)(rows), dtype)
        log.info("longest batch fits in GPU memory: %s (peak %.1f GB)", ok, torch.cuda.max_memory_allocated() / 2**30)
        if not ok and not checkpointing:
            log.warning("turning on gradient checkpointing: same result, less memory, slower")
            checkpointing = True
            model.enable_input_require_grads()
        set_seed(seed)                                   # the check used random numbers for dropout
    per_epoch = math.ceil(math.ceil(len(encoded["train"]) / t["batch_size"]) / t["gradient_accumulation"])
    steps = max(1, math.ceil(per_epoch * t["epochs"]))
    every = max(1, steps // t["checkpoints"])
    args = TrainingArguments(
        output_dir=str(out / "checkpoints"), num_train_epochs=t["epochs"], learning_rate=float(t["learning_rate"]),
        per_device_train_batch_size=t["batch_size"], per_device_eval_batch_size=t["batch_size"],
        gradient_accumulation_steps=t["gradient_accumulation"],
        **({"gradient_checkpointing": True} if checkpointing else {}),
        warmup_steps=max(1, round(steps * t["warmup_fraction"])), weight_decay=t["weight_decay"], lr_scheduler_type="cosine",
        eval_strategy="steps", eval_steps=every, save_strategy="steps", save_steps=every, logging_steps=t["logging_steps"],
        fp16=dtype == torch.float16, bf16=dtype == torch.bfloat16, seed=seed, data_seed=seed,
        remove_unused_columns=False, prediction_loss_only=True, report_to="none", use_cpu=not torch.cuda.is_available())
    trainer = Trainer(model=model, args=args, train_dataset=encoded["train"], eval_dataset=encoded["val"],
                      data_collator=Collator(tokenizer.pad_token_id), callbacks=[Progress()])
    last = get_last_checkpoint(args.output_dir) if (out / "checkpoints").exists() else None
    if last:
        log.info("resuming from %s", last)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    trainer.train(resume_from_checkpoint=last)
    summary = {
        "run": run, "model": name, "seed": seed, "train_rows": len(encoded["train"]), "skipped_over_length": skipped,
        "parameters": n_params, "trainable_parameters": trainable, "optimizer_steps": trainer.state.global_step,
        "training_seconds_this_session": round(time.time() - t0, 1), "resumed": bool(last),
        "estimated_memory_gb": estimate, "gradient_checkpointing_used": checkpointing,
        "measured_peak_memory_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2) if torch.cuda.is_available() else None,
        "hardware": hardware(), "config": {"model": cfg["model"], "training": t}, "history": trainer.state.log_history}
    write_json(out / "training.json", summary)
    return summary
