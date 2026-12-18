"""Publish to the Hugging Face Hub, reading HF_TOKEN from the environment.

  python -m scripts.publish dataset --repo USER/naamapadam-hi-ner-json
  python -m scripts.publish model   --repo USER/qwen3-1.7b-hindi-ner-lora
  python -m scripts.publish github  --url https://github.com/USER/REPO     (records the link only)
Repositories are created private unless --public is given. Add --dry-run to write the card and stop.
"""
import argparse
import json
import os

from src.utils.common import RESULTS, WORK, load_config, read_json, write_json
from scripts.build_report import b_cleaning, b_json, b_results, table

LICENCE_NOTE = ("The source dataset card states CC0-1.0, while the `naamapadam.py` script in the same repository carries "
                "a CC BY-NC 4.0 line. This derivative follows the card; check with AI4Bharat before commercial use.")
CITE = "Mhaske et al. (2023), *Naamapadam: A Large-Scale Named Entity Annotated Data for Indic Languages*, ACL 2023, arXiv:2212.10168."


def dataset_card(cfg, sizes, commit):
    return f"""---
license: cc0-1.0
language: [hi]
task_categories: [token-classification, text-generation]
source_datasets: [ai4bharat/naamapadam]
---
# Naamapadam Hindi, cleaned, as JSON targets

A cleaned Hindi subset of [ai4bharat/naamapadam](https://huggingface.co/datasets/ai4bharat/naamapadam) (commit `{commit}`)
for training models that answer with `{{"entities": [{{"text": ..., "type": "PER|ORG|LOC"}}]}}`.

**Attribution:** {CITE}

**Licence:** {LICENCE_NOTE}

## Splits
{table(["Split", "Rows", "Contents"], [("train", sizes["train_clean_full"], "cleaned, machine-labelled"), ("validation", sizes["validation"], "machine-labelled; test overlap and repeats removed")])}

The human-labelled test split is not copied here. Take it from the source dataset.

## Schema
`id` (source split and line number), `text` (tokens joined by spaces), `tokens`, `ner_tags` (BIO strings),
`entities` (list of `text` and `type`, in order, repeated mentions kept).

## Cleaning
Rows were removed, never relabelled.

{b_cleaning()}

## Intended use and limitations
Research on Hindi named entity recognition. Labels were projected from English by machine and still contain
errors. The rules favour names labelled consistently across the corpus, so truly ambiguous names are under-represented.
"""


def model_card(cfg, run, repo):
    t, base = run["config"]["training"], cfg["model"]["name"]
    return f"""---
license: apache-2.0
base_model: {base}
library_name: peft
language: [hi]
datasets: [ai4bharat/naamapadam]
pipeline_tag: text-generation
---
# Hindi NER as JSON: LoRA adapter for {base}

Extracts person, organisation and location names from a Hindi sentence as JSON.

- **Architecture:** decoder-only transformer, {run['parameters']:,} parameters, plus {run['trainable_parameters']:,} LoRA parameters
- **Method:** LoRA, r={t['lora']['r']}, alpha={t['lora']['alpha']}, dropout={t['lora']['dropout']}, on {', '.join(t['lora']['target_modules'])}
- **Quantization of the base in training:** {cfg['model']['quantization']}
- **Data:** {run['train_rows']:,} cleaned rows from Naamapadam Hindi (machine-labelled)
- **Training:** {t['epochs']} epochs, learning rate {t['learning_rate']}, batch {t['batch_size']} x {t['gradient_accumulation']}, seed {run['seed']}, {run['hardware']['gpu'] or 'CPU'}, {run['training_seconds_this_session'] / 60:.1f} min
- **Checkpoint:** best entity F1 on held-out validation rows

## Results on the human-labelled test split
{b_results().split(chr(10) + chr(10) + '![')[0]}

{b_json()}

Exact match on text and type. Unparseable output counts as no prediction.

## Use
```python
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer
tok = AutoTokenizer.from_pretrained("{repo}")
model = PeftModel.from_pretrained(AutoModelForCausalLM.from_pretrained("{base}", device_map="auto"), "{repo}")
```
Use the exact prompt in `src/models/prompting.py` of the code repository.

## Limitations
Trained on labels projected by machine from English. Only PER, ORG and LOC. Input is expected as space-separated
tokens. Validate the JSON before relying on it, and do not use it to make decisions about people.
"""


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["dataset", "model", "github"])
    ap.add_argument("--repo")
    ap.add_argument("--url")
    ap.add_argument("--public", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    links_path = RESULTS / "published.json"
    links = read_json(links_path) if links_path.exists() else {}
    if a.what == "github":
        if not a.url:
            ap.error("--url is required")
        write_json(links_path, {**links, "github": a.url})
        return
    if not a.repo:
        ap.error("--repo is required")
    cfg, token = load_config(), os.environ.get("HF_TOKEN")
    if not token and not a.dry_run:
        raise SystemExit("HF_TOKEN is not set. Use a Colab or Kaggle secret; never write it into a file.")
    if a.what == "dataset":
        card = dataset_card(cfg, read_json(RESULTS / "prepared_splits.json"), read_json(RESULTS / "dataset_card_check.json")["commit"])
    else:
        run = WORK / "runs" / read_json(RESULTS / "finetuned_metrics.json")["run"]
        card = model_card(cfg, read_json(run / "training.json"), a.repo)
    card_path = WORK / f"{a.what}_card.md"
    card_path.write_text(card, encoding="utf-8")
    if a.dry_run:
        print(f"card written to {card_path}; nothing uploaded")
        return
    from huggingface_hub import HfApi
    api, kind = HfApi(token=token), a.what
    api.create_repo(a.repo, repo_type=kind, private=not a.public, exist_ok=True)
    if kind == "dataset":
        from datasets import load_dataset
        files = {s: str(WORK / "data" / f"{f}.jsonl") for s, f in (("train", "train_clean_full"), ("validation", "validation"))}
        load_dataset("json", data_files=files).push_to_hub(a.repo, token=token)
        # push_to_hub writes the split metadata into the card; keep it and add ours
        from huggingface_hub import DatasetCard
        ours, theirs = DatasetCard(card), DatasetCard.load(a.repo, token=token)
        for k, v in theirs.data.to_dict().items():
            setattr(ours.data, k, getattr(ours.data, k, None) or v)
        ours.push_to_hub(a.repo, token=token)
    else:
        api.upload_folder(repo_id=a.repo, folder_path=str(run / "adapter"), ignore_patterns=["README.md"])
        api.upload_file(path_or_fileobj=str(card_path), path_in_repo="README.md", repo_id=a.repo)
        api.upload_file(path_or_fileobj=json.dumps(read_json(run / "training.json")["config"], indent=2).encode(),
                        path_in_repo="training_config.json", repo_id=a.repo)
    url = f"https://huggingface.co/{'datasets/' if kind == 'dataset' else ''}{a.repo}"
    if a.public:
        write_json(links_path, {**links, kind: url})
    print(url, "" if a.public else "(private: rerun with --public, or change it in the repository settings, before submitting)")


if __name__ == "__main__":
    main()
