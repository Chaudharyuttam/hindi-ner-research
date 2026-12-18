"""All model stages. Each skips work already on disk, so a lost session resumes where it stopped.

  python -m scripts.pipeline all
  python -m scripts.pipeline models | baseline | size | seed2 | ablation | evaluate
"""
import argparse
import copy
import gc
import os
import shutil

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")   # Kaggle T4x2: one GPU, or Trainer would use DataParallel

import torch

from src.evaluation.bootstrap import bootstrap
from src.evaluation.error_analysis import analyse
from src.evaluation.scorer import score
from src.models.finetune import train
from src.models.generate import generate, load_outputs
from src.models.loading import count_parameters, load_base, load_tokenizer
from src.models.model_selection import describe, token_stats
from src.utils.common import RESULTS, WORK, hardware, load_config, log, read_json, read_jsonl, write_json, write_jsonl
from src.utils.json_parser import strict_problems, to_json


def data(name):
    path = WORK / "data" / f"{name}.jsonl"
    if not path.exists():
        raise SystemExit(f"{path} is missing: run  python -m scripts.prepare_data  first")
    return read_jsonl(path)


def free():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def run_generation(model, tok, examples, path, cfg, shots=()):
    g = cfg["generation"]
    return [r["raw"] for r in generate(model, tok, examples, path, shots, g["batch_size"], g["max_new_tokens"])]


def stage_models(cfg):
    """Tokenizer and size table, then few-shot F1 of each candidate on validation, never on test."""
    out = RESULTS / "model_selection.json"
    if out.exists():
        return
    val = data("val_loss")
    rows = [describe(m, [e["text"] for e in val]) for m in cfg["model"]["candidates"]]
    shots = read_json(WORK / "data" / "fewshot.json")
    probe = val[:cfg["model"]["probe_size"]]
    for row in rows:
        if "error" in row:
            continue
        tok, model = load_tokenizer(row["model"]), load_base(row["model"], cfg["model"]["quantization"])
        row["parameters"] = count_parameters(model)
        path = WORK / "outputs" / f"probe_{row['model'].replace('/', '__')}.jsonl"
        raws = run_generation(model, tok, probe, path, cfg, shots)
        result = score(probe, raws)[0]
        row["probe_validation_f1"] = result["metrics"]["overall"]["f1"]
        row["probe_invalid_json_pct"] = result["json_validity"]["invalid_pct"]
        row["probe_seconds_per_sentence"] = round(sum(r["seconds"] for r in load_outputs(path, probe)) / len(probe), 3)
        del model
        free()
    write_json(out, {"measured_on": f"{len(val)} validation sentences; few-shot probe on {len(probe)}",
                     "selected": cfg["model"]["name"], "candidates": rows, "hardware": hardware()})


def stage_baseline(cfg):
    out = RESULTS / "baseline_metrics.json"
    if out.exists():
        return
    test, shots = data("test"), read_json(WORK / "data" / "fewshot.json")
    tok, model = load_tokenizer(cfg["model"]["name"]), load_base(cfg["model"]["name"], cfg["model"]["quantization"])
    results = {}
    for k in cfg["baseline"]["shots"]:
        raws = run_generation(model, tok, test, WORK / "outputs" / f"baseline_{k}shot_test.jsonl", cfg, shots[:k])
        results[f"{k}-shot"], preds, _ = score(test, raws)
        write_jsonl(RESULTS / f"baseline_{k}shot_predictions.jsonl", [{"entities": p} for p in preds])
    # The stronger prompt is the reference, which makes the reported improvement conservative.
    best = max(results, key=lambda k: results[k]["metrics"]["overall"]["f1"])
    write_json(out, {"model": cfg["model"]["name"], "reference": best, "fewshot_ids": [s["id"] for s in shots],
                     "results": results, "hardware": hardware()})
    del model
    free()


def run_name(arm, size, seed):
    return f"{arm}_n{size}_s{seed}"


def train_and_select(cfg, arm, size, seed):
    """Train, then pick the checkpoint with the best entity F1 on val_select (ties: the earlier one)."""
    from peft import PeftModel
    name = run_name(arm, size, seed)
    run_dir, done = WORK / "runs" / name, WORK / "runs" / name / "selection.json"
    if done.exists():
        return read_json(done)
    if not (run_dir / "training.json").exists():
        rows = data(f"train_{arm}")
        if len(rows) < size:
            raise ValueError(f"only {len(rows)} {arm} rows available, {size} requested")
        c = copy.deepcopy(cfg)
        train(name, rows[:size], data("val_loss"), c, seed)
        free()
    history = [h for h in read_json(run_dir / "training.json")["history"] if "eval_loss" in h]
    val, tok = data("val_select"), load_tokenizer(cfg["model"]["name"])
    ckpts = sorted((run_dir / "checkpoints").glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[1]))
    scores = []
    base = load_base(cfg["model"]["name"], cfg["model"]["quantization"])
    for ck in ckpts:
        model = PeftModel.from_pretrained(base, str(ck))
        raws = run_generation(model, tok, val, WORK / "outputs" / f"{name}_{ck.name}_val.jsonl", cfg)
        base = model.unload()                          # drop the adapter, keep the base model loaded
        step = int(ck.name.split("-")[1])
        scores.append({"step": step, "val_f1": score(val, raws)[0]["metrics"]["overall"]["f1"],
                       "val_loss": next((h["eval_loss"] for h in history if h["step"] == step), None)})
        log.info("%s %s", name, scores[-1])
    best = max(scores, key=lambda s: s["val_f1"])
    adapter = run_dir / "adapter"
    shutil.copytree(run_dir / "checkpoints" / f"checkpoint-{best['step']}", adapter, dirs_exist_ok=True,
                    ignore=shutil.ignore_patterns("optimizer*", "scheduler*", "rng_state*", "scaler*", "training_args*", "trainer_state*"))
    tok.save_pretrained(adapter)
    result = {"run": name, "arm": arm, "size": size, "seed": seed, "best": best, "checkpoints": scores}
    write_json(done, result)
    del base
    free()
    return result


def stage_size(cfg):
    """Cleaned-data runs of growing size. The final size is the best on validation F1."""
    runs = [train_and_select(cfg, "clean", n, cfg["seed"]) for n in cfg["training"]["sizes"]]
    best = max(runs, key=lambda r: r["best"]["val_f1"])
    write_json(RESULTS / "size_selection.json", {"selected_size": best["size"], "runs": runs})
    return best["size"]


def final_size():
    path = RESULTS / "size_selection.json"
    if not path.exists():
        raise SystemExit("run the size stage first")
    return read_json(path)["selected_size"]


def test_outputs(cfg, name):
    """Test generation for one finished run."""
    from peft import PeftModel
    test, path = data("test"), WORK / "outputs" / f"{name}_test.jsonl"
    if not (path.exists() and len(read_jsonl(path)) == len(test)):
        tok = load_tokenizer(cfg["model"]["name"])
        base = load_base(cfg["model"]["name"], cfg["model"]["quantization"])
        model = PeftModel.from_pretrained(base, str(WORK / "runs" / name / "adapter"))
        run_generation(model, tok, test, path, cfg)
        del model, base
        free()
    return load_outputs(path, test)


def write_predictions(examples, preds, path):
    """One required-format JSON object per test row, in test order, then re-read and validated."""
    path.write_text("".join(to_json(p) + "\n" for p in preds), encoding="utf-8")
    lines = path.read_text(encoding="utf-8").split("\n")[:-1]
    assert len(lines) == len(examples), f"{len(lines)} lines for {len(examples)} test rows"
    assert not any(strict_problems(x) for x in lines), "a line breaks the required format"


def stage_evaluate(cfg):
    """Test is read here for the fine-tuned models, after every choice has been made on validation."""
    size, seed, seed2 = final_size(), cfg["seed"], cfg["training"]["second_seed"]
    test = data("test")
    names = {"finetuned": run_name("clean", size, seed), "finetuned_seed2": run_name("clean", size, seed2),
             "unfiltered": run_name("raw", size, seed)}
    names = {k: n for k, n in names.items() if (WORK / "runs" / n / "selection.json").exists()}
    outputs = {k: test_outputs(cfg, n) for k, n in names.items()}
    scored = {k: score(test, [r["raw"] for r in v]) for k, v in outputs.items()}
    result, preds, _ = scored["finetuned"]
    raws = [r["raw"] for r in outputs["finetuned"]]
    write_json(RESULTS / "finetuned_metrics.json", {"run": names["finetuned"], **result,
               "all_runs": {k: {"run": names[k], "metrics": v[0]["metrics"], "json_validity": v[0]["json_validity"]}
                            for k, v in scored.items()}})
    write_predictions(test, preds, RESULTS / "predictions.jsonl")

    baseline = read_json(RESULTS / "baseline_metrics.json")
    base_rows = load_outputs(WORK / "outputs" / f"baseline_{baseline['reference'].split('-')[0]}shot_test.jsonl", test)
    systems = {"baseline": score(test, [r["raw"] for r in base_rows])[2], **{k: v[2] for k, v in scored.items()}}
    pairs = [("baseline", "finetuned")] + [(k, "finetuned") for k in ("unfiltered", "finetuned_seed2") if k in systems]
    write_json(RESULTS / "confidence_intervals.json",
               bootstrap(systems, pairs, cfg["evaluation"]["bootstrap_resamples"], cfg["seed"]))
    if "unfiltered" in scored:
        write_json(RESULTS / "ablation_results.json", {
            "single_variable": "label-quality cleaning on/off; model, size, seed, hyperparameters and evaluation identical",
            "training_rows": size, "cleaned": scored["finetuned"][0]["metrics"], "unfiltered": scored["unfiltered"][0]["metrics"]})
    write_json(RESULTS / "error_summary.json",
               analyse(test, raws, preds, data("train_clean"), RESULTS / "error_analysis.csv"))
    tok = load_tokenizer(cfg["model"]["name"])
    seconds = sum(r["seconds"] for r in outputs["finetuned"])
    with_text = [e["text"] for e in test if e["text"].strip()]
    write_json(RESULTS / "inference_cost.json", {
        **token_stats(tok, with_text), "test_sentences": len(with_text), "empty_test_rows": len(test) - len(with_text),
        "total_seconds": round(seconds, 2), "seconds_per_sentence": round(seconds / len(with_text), 4),
        "batch_size": cfg["generation"]["batch_size"],
        "output_tokens_per_sentence": round(sum(r["new_tokens"] for r in outputs["finetuned"]) / len(with_text), 2),
        "note": "generation time only, excluding model loading", "hardware": hardware()})
    write_json(RESULTS / "training_history.json",
               {p.parent.name: read_json(p) for p in sorted((WORK / "runs").glob("*/training.json"))})


def main():
    cfg = load_config()
    stages = {"models": lambda: stage_models(cfg), "baseline": lambda: stage_baseline(cfg),
              "size": lambda: stage_size(cfg),
              "seed2": lambda: train_and_select(cfg, "clean", final_size(), cfg["training"]["second_seed"]),
              "ablation": lambda: train_and_select(cfg, "raw", final_size(), cfg["seed"]),
              "evaluate": lambda: stage_evaluate(cfg)}
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=[*stages, "all"])
    chosen = ap.parse_args().stage
    for name in (stages if chosen == "all" else [chosen]):
        log.info("=== stage: %s ===", name)
        stages[name]()


if __name__ == "__main__":
    main()
