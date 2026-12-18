"""Reproduce the reported test scores from the published adapter. No training, one T4, about 15 minutes.

  python -m scripts.reproduce_from_hub
  python -m scripts.reproduce_from_hub --adapter USER/REPO      (or a local adapter folder)
"""
import argparse
import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")

from peft import PeftModel

from scripts.pipeline import write_predictions
from src.data.bio_to_json import to_example
from src.data.load_dataset import fetch_archive, read_split
from src.evaluation.scorer import score
from src.models.generate import generate
from src.models.loading import load_base, load_tokenizer
from src.utils.common import RESULTS, WORK, hardware, load_config, read_json, write_json


def main():
    published = RESULTS / "published.json"
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--adapter", default=read_json(published)["model"].split("huggingface.co/")[1] if published.exists() else None)
    adapter = ap.parse_args().adapter
    if not adapter:
        ap.error("--adapter is required")
    cfg, g = load_config(), load_config()["generation"]
    path, sha = fetch_archive(cfg)
    test = [to_example(r) for r in read_split(path, cfg["dataset"]["language"], "test")[0]]
    tokenizer = load_tokenizer(cfg["model"]["name"])
    model = PeftModel.from_pretrained(load_base(cfg["model"]["name"], cfg["model"]["quantization"]), adapter)
    out = WORK / "reproduced"
    raws = [r["raw"] for r in generate(model, tokenizer, test, out / "raw_outputs.jsonl", (), g["batch_size"], g["max_new_tokens"])]
    result, preds, _ = score(test, raws)
    write_predictions(test, preds, out / "predictions.jsonl")
    write_json(out / "metrics.json", {"adapter": adapter, "dataset_commit": sha, "hardware": hardware(), **result})
    reported = read_json(RESULTS / "finetuned_metrics.json")["metrics"] if (RESULTS / "finetuned_metrics.json").exists() else {}
    print(f"\n{'type':8} {'precision':>9} {'recall':>9} {'F1':>9} {'reported F1':>12}")
    for k in ("PER", "ORG", "LOC", "overall"):
        m = result["metrics"][k]
        print(f"{k:8} {m['precision']:9.4f} {m['recall']:9.4f} {m['f1']:9.4f} {reported.get(k, {}).get('f1', float('nan')):12.4f}")
    committed = RESULTS / "predictions.jsonl"
    if committed.exists():
        a, b = committed.read_text(encoding="utf-8").splitlines(), (out / "predictions.jsonl").read_text(encoding="utf-8").splitlines()
        print(f"rows identical to the committed predictions.jsonl: {sum(x == y for x, y in zip(a, b))} of {len(a)}")


if __name__ == "__main__":
    main()
