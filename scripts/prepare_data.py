"""Part 2: inspect, audit, clean and convert the dataset.   python -m scripts.prepare_data"""
import csv
import json
import random
import re

from src.data.analyze_dataset import split_stats
from src.data.bio_to_json import to_example
from src.data.clean_dataset import Ledger, clean, safe_pool
from src.data.leakage_check import leakage_report, normal_key
from src.data.load_dataset import fetch_archive, malformed_reason, read_split
from src.data.noise import DETECTORS
from src.utils.common import RESULTS, WORK, load_config, log, write_json, write_jsonl
from src.utils.json_parser import strict_problems, to_json


def card_check(cfg, sha, schemas, stats):
    """Brief vs card vs files. The licence lines are re-read from the live repo when reachable."""
    d, licences = cfg["dataset"], {}
    if sha != "local-file":
        from huggingface_hub import hf_hub_download
        for name in ("README.md", "naamapadam.py"):
            try:
                path = hf_hub_download(d["repo"], name, repo_type="dataset", revision=sha)
                text = open(path, encoding="utf-8").read()
                licences[name] = re.findall(r"^.*licen[cs]e.*$", text, flags=re.I | re.M)[:8]
            except Exception as e:                                           # report it, do not hide it
                licences[name] = [f"could not read: {e}"]
    rows = {s: {"brief": d["expected_rows"][s], "card": d["card_rows"][s], "actual": stats[s]["rows"],
                "matches_brief": stats[s]["rows"] == d["expected_rows"][s],
                "matches_card": stats[s]["rows"] == d["card_rows"][s]} for s in stats}
    return {"commit": sha, "raw_schema": schemas, "row_counts": rows, "licence_lines": licences}


def write_noise_examples(rows, path):
    """Up to 15 real flagged rows per rule, for reading by hand."""
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["rule", "id", "evidence", "sentence_with_tags", "my_verdict (wrong label / fine / unsure)"])
        w.writerows(rows)


def main():
    cfg = load_config()
    c, lang = cfg["cleaning"], cfg["dataset"]["language"]
    rng = random.Random(cfg["seed"])
    path, sha = fetch_archive(cfg)
    loaded = {s: read_split(path, lang, s) for s in ("train", "validation", "test")}
    splits = {s: v[0] for s, v in loaded.items()}
    stats = {s: split_stats(r) for s, r in splits.items()}
    write_json(RESULTS / "dataset_stats.json", stats)
    write_json(RESULTS / "dataset_card_check.json", card_check(cfg, sha, {s: v[1] for s, v in loaded.items()}, stats))
    log.info("leakage check")
    leak = leakage_report({s: [r for r in rows if malformed_reason(r) is None] for s, rows in splits.items()})

    # Test is frozen: only converted. A malformed test row is a hard stop, not something to drop.
    bad = [(r["id"], malformed_reason(r)) for r in splits["test"] if malformed_reason(r) not in (None, "empty") or (not r["tokens"] and r["tags"])]
    if bad:
        raise ValueError(f"malformed test rows, decide by hand how to score them: {bad[:5]}")
    test_keys = {normal_key(r) for r in splits["test"]}
    val, seen = [], set()
    for r in splits["validation"]:
        k = normal_key(r)
        if malformed_reason(r) is None and k not in test_keys and k not in seen:
            seen.add(k)
            val.append(r)
    leak["validation_rows_after_removing_test_overlap_and_repeats"] = len(val)
    write_json(RESULTS / "leakage.json", leak)

    ledger = Ledger(splits["train"])
    safe = safe_pool(splits["train"], splits["validation"], splits["test"], c, ledger)
    log.info("cleaning %d rows", len(safe))
    cleaned, noise, flagged = clean(safe, c, ledger)
    write_json(RESULTS / "cleaning_ledger.json", {"initial_rows": ledger.start, "rules": ledger.rules, "final_rows": len(cleaned)})
    write_json(RESULTS / "label_noise.json", noise)

    # A random sample of flagged rows per detector, so the rules can be judged by eye.
    found = {d: [] for d in DETECTORS}
    rng.shuffle(flagged)
    for r, evidence in flagged:
        for d, why in evidence.items():
            if len(found[d]) < 15:
                found[d].append([d, r["id"], "; ".join(why[:3]),
                                 " ".join(f"{t}/{g}" if g != "O" else t for t, g in zip(r["tokens"], r["tags"])), ""])
    write_noise_examples([x for d in DETECTORS for x in found[d]], RESULTS / "noise_examples.csv")

    # Few-shot demonstrations come from cleaned training rows that are kept out of the training pool.
    rng.shuffle(cleaned)
    examples = [to_example(r) for r in cleaned]
    wanted = [lambda e: {x["type"] for x in e["entities"]} >= {"PER", "ORG"} and len(e["text"].split()) < 25,
              lambda e: any(x["type"] == "LOC" for x in e["entities"]) and len(e["text"].split()) < 25,
              lambda e: not e["entities"]]
    shots = []
    for want in wanted:
        hit = next((e for e in examples if want(e) and e not in shots), None)
        if hit is None:
            log.warning("no training row matches a few-shot slot (e.g. no entity-free rows); using another row")
            hit = next(e for e in examples if e not in shots)
        shots.append(hit)
    shot_ids = {e["id"] for e in shots}
    examples = [e for e in examples if e["id"] not in shot_ids]
    raw = [to_example(r) for r in rng.sample(safe, min(len(safe), c["pool_size"] + 10)) if r["id"] not in shot_ids]
    rng.shuffle(val)
    val_examples = [to_example(r) for r in val]
    a, b = c["val_loss_size"], c["val_loss_size"] + c["val_select_size"]
    outputs = {"train_clean": examples[:c["pool_size"]], "train_raw": raw[:c["pool_size"]],
               "train_clean_full": examples, "validation": val_examples,
               "val_loss": val_examples[:a], "val_select": val_examples[a:b],
               "test": [to_example(r) for r in splits["test"]]}
    for name, rows in outputs.items():
        for e in rows:                                   # conversion invariants, checked on every row
            assert not strict_problems(to_json(e["entities"])), e
            assert all(x["text"] in e["text"] for x in e["entities"]), e
        write_jsonl(WORK / "data" / f"{name}.jsonl", rows)
    held_out = {normal_key(e) for n in ("test", "validation") for e in outputs[n]}
    for name in ("train_clean", "train_raw", "train_clean_full"):
        assert not any(normal_key(e) in held_out for e in outputs[name]), f"leak in {name}"
    write_json(WORK / "data" / "fewshot.json", shots)
    write_json(RESULTS / "prepared_splits.json", {k: len(v) for k, v in outputs.items()})
    log.info("prepared: %s", json.dumps({k: len(v) for k, v in outputs.items()}))


if __name__ == "__main__":
    main()
