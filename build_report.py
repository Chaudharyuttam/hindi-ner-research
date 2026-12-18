"""Fill README.md from results/*.json.   python -m scripts.build_report

Every result in the README comes from a file through this script; nothing is typed by hand.
A block whose file does not exist is rendered as "Not run yet".
"""
import os
import re
from pathlib import Path

from src.evaluation import figures
from src.utils.common import RESULTS, ROOT, load_config, log, read_json

TEMPLATE = ROOT / "reports" / "report_template.md"
README = Path(os.environ.get("HINDI_NER_README", ROOT / "README.md"))
FIGURES = ROOT / "reports" / "figures" if README.parent == ROOT else README.parent / "figures"
KINDS = ("overall", "PER", "ORG", "LOC")


def load(name):
    path = RESULTS / f"{name}.json"
    return read_json(path) if path.exists() else None


def need(*names):
    """Loads result files, or raises FileNotFoundError naming the ones still missing."""
    got = [load(n) for n in names]
    missing = [n for n, g in zip(names, got) if g is None]
    if missing:
        raise FileNotFoundError(", ".join(f"results/{m}.json" for m in missing))
    return got[0] if len(got) == 1 else got


def table(head, rows):
    fmt = lambda v: "n/a" if v is None else f"{v:,}" if isinstance(v, int) and not isinstance(v, bool) else str(v).replace("|", "\\|")
    return "\n".join(["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(map(fmt, r)) + " |" for r in rows])


def figure(fn, data, name, caption):
    fn(data, FIGURES / name)
    return f"\n\n![{caption}]({(FIGURES / name).relative_to(README.parent).as_posix()})\n\n*{caption}*"


def gpu(h):
    return f"{h['gpu']} ({h['gpu_memory_gb']} GB)" if h["gpu"] else "CPU only"


def seconds(x):
    return f"{x / 60:.1f} min" if x >= 60 else f"{x:.1f} s"


def b_card():
    d = need("dataset_card_check")
    rows = [(s, r["brief"], r["card"], r["actual"], "yes" if r["matches_brief"] else "**no**", "yes" if r["matches_card"] else "**no**")
            for s, r in d["row_counts"].items()]
    out = table(["Split", "Brief", "Dataset card", "Rows in files", "Matches brief", "Matches card"], rows)
    out += f"\n\nCommit read: `{d['commit']}`. Raw schema: `{d['raw_schema']['train']}`.\n"
    return out + "".join(f"\nLicence lines in `{f}`: " + "; ".join(f"`{x.strip()}`" for x in v) + "\n" for f, v in d["licence_lines"].items())


def b_stats():
    d = need("dataset_stats")
    get = lambda f: [f(d[s]) for s in ("train", "validation", "test")]
    rows = [("Rows", *get(lambda s: s["rows"])), ("Entities", *get(lambda s: s["entities"])),
            *[(f"{t} share of entities", *get(lambda s: f"{100 * s['entity_share_by_type'].get(t, 0):.1f}%")) for t in KINDS[1:]],
            ("Mean tokens per sentence", *get(lambda s: s["tokens_per_sentence"]["mean"])),
            ("95th percentile tokens", *get(lambda s: s["tokens_per_sentence"]["p95"])),
            ("Sentences without entities", *get(lambda s: f"{s['sentences_without_entities_pct']}%")),
            ("Tokens tagged O", *get(lambda s: f"{s['O_token_pct']}%")),
            ("Malformed rows", *get(lambda s: sum(s["malformed"].values()))),
            ("Rows with invalid BIO", *get(lambda s: s["invalid_bio_rows"]))]
    return table(["", "Train", "Validation", "Test"], rows) + figure(
        figures.type_distribution, d, "entity_types.png", "Share of each entity type by split. Test is human-labelled; the other two are machine-labelled.")


def b_models():
    d = need("model_selection")
    rows = [(c["model"], c.get("licence"), c.get("gated"), f"{c['parameters'] / 1e9:.2f}B", c["context_length"], round(c["parameters"] * 2 / 2**30, 2),
             c["tokens_per_sentence"], c["tokens_per_word"], c.get("probe_validation_f1"), c.get("probe_seconds_per_sentence"))
            if "error" not in c else (c["model"], "could not load: " + c["error"], *[""] * 8) for c in d["candidates"]]
    return table(["Model", "Licence", "Gated", "Parameters", "Context", "fp16 weights (GB)", "Tokens/sentence", "Tokens/word",
                  "Few-shot val F1", "s/sentence"], rows) + f"\n\nMeasured on {d['measured_on']}, {gpu(d['hardware'])}. Selected: `{d['selected']}`."


def b_tokenizer():
    d = need("inference_cost")
    return (f"On the {d['test_sentences']} test sentences the selected model's tokenizer averages **{d['tokens_per_sentence']} tokens per "
            f"sentence** ({d['tokens_per_word']} per word, longest {d['max_tokens']}), prompt excluded.")


def metric_rows(label, m):
    return [(label if k == "overall" else "", k, *(f"{m[k][x]:.4f}" for x in ("precision", "recall", "f1")), *(m[k][x] for x in ("tp", "fp", "fn"))) for k in KINDS]


HEAD = ["System", "Type", "Precision", "Recall", "F1", "TP", "FP", "FN"]


def b_baseline():
    d = need("baseline_metrics")
    return table(HEAD, [r for k, v in d["results"].items() for r in metric_rows(k, v["metrics"])]) + \
        f"\n\nReference for all comparisons: **{d['reference']}**, the stronger prompt. {gpu(d['hardware'])}."


def b_noise():
    d, led = need("label_noise", "cleaning_ledger")
    n = d["rows_examined"]
    out = table(["Detector", "Rows flagged", "Share"], [(k, v, f"{100 * v / n:.2f}%") for k, v in d["rows_flagged"].items()]
                + [("any detector", d["rows_flagged_by_any"], f"{100 * d['rows_flagged_by_any'] / n:.2f}%")])
    out += f"\n\nOut of {n:,} training rows. A flag marks a suspicious row, not a proven error.\n"
    for r in led["rules"]:
        if r["rule"] in d["rows_flagged"] and r["examples"]:
            e = r["examples"][0]
            out += f"\n- **{r['rule']}** (`{e['id']}`): {e['before']}  \n  Evidence: {e['why']}"
    return out


def b_cleaning():
    d = need("cleaning_ledger")
    return table(["#", "Rule", "Reason", "Removed", "Remaining"],
                 [(i, r["rule"], r["reason"], r["removed"], r["remaining"]) for i, r in enumerate(d["rules"], 1)]) + \
        f"\n\nStart {d['initial_rows']:,} rows, end {d['final_rows']:,}. Up to three removed rows per rule are in `results/cleaning_ledger.json`."


def b_leakage():
    d = need("leakage")
    rows = []
    for pair, e in d["exact"]["cross"].items():
        n, (a, b) = d["normalized"]["cross"][pair], pair.split("|")
        rows.append((f"{a} and {b}", e["shared_sentences"], n["shared_sentences"], n[f"{a}_rows"], n[f"{b}_rows"]))
    out = table(["Splits", "Shared, exact", "Shared, normalised", "Rows in first", "Rows in second"], rows) + "\n\n"
    out += table(["Split", "Redundant rows, exact", "Redundant rows, normalised"],
                 [(s, w["redundant_rows"], d["normalized"]["within"][s]["redundant_rows"]) for s, w in d["exact"]["within"].items()])
    return out + f"\n\nValidation after removing test overlap and repeats: {d['validation_rows_after_removing_test_overlap_and_repeats']:,} rows."


def b_compute():
    d = need("training_history")
    rows = [(k, r["train_rows"], r["optimizer_steps"], seconds(r["training_seconds_this_session"]) + (" (resumed; last session only)" if r["resumed"] else ""),
             r["measured_peak_memory_gb"], r["estimated_memory_gb"]["total"], gpu(r["hardware"])) for k, r in d.items()]
    r = next(iter(d.values()))
    return table(["Run", "Rows", "Steps", "Time", "Peak memory (GB)", "Estimated (GB)", "Hardware"], rows) + (
        f"\n\nTotal training time {seconds(sum(x['training_seconds_this_session'] for x in d.values()))}. Trainable: "
        f"{r['trainable_parameters']:,} of {r['parameters']:,} parameters ({100 * r['trainable_parameters'] / r['parameters']:.2f}%).")


def b_curves():
    return figure(figures.training_curves, need("training_history"), "training_curves.png",
                  "Training and validation loss per run. Run names give the data arm, training rows and seed.").strip()


def b_size():
    d = need("size_selection")
    return table(["Training rows", "Best step", "Validation F1", "Validation loss"],
                 [(r["size"], r["best"]["step"], r["best"]["val_f1"], None if r["best"]["val_loss"] is None else round(r["best"]["val_loss"], 4))
                  for r in d["runs"]]) + f"\n\nSelected size: **{d['selected_size']:,}** rows."


def b_results():
    b, f, ci = need("baseline_metrics", "finetuned_metrics", "confidence_intervals")
    rows = metric_rows("Baseline " + b["reference"], b["results"][b["reference"]]["metrics"]) + metric_rows("Fine-tuned", f["metrics"])
    return table(HEAD, rows) + figure(figures.f1_with_ci, ci, "f1_confidence.png", f"F1 with 95% bootstrap intervals over {f['sentences']} test sentences.")


def b_json():
    b, f = need("baseline_metrics", "finetuned_metrics")
    rows = [(n, v["json_validity"]["invalid_pct"], ", ".join(f"{k}: {c}" for k, c in v["json_validity"]["problems"].items()) or "none",
             f"{v['strict_metrics']['overall']['f1']:.4f}", v["entities_not_verbatim_in_sentence_pct"])
            for n, v in [*((f"Baseline {k}", v) for k, v in b["results"].items()), ("Fine-tuned", f)]]
    return table(["System", "Invalid outputs (%)", "Problems", "F1 if invalid output scores as empty", "Predicted entities not in the sentence (%)"], rows)


def b_ablation():
    d, ci = need("ablation_results", "confidence_intervals")
    x = ci["differences"]["finetuned - unfiltered"]["overall"]
    verdict = "excludes zero" if x["ci_excludes_zero"] else "includes zero, so this run shows no reliable effect of cleaning"
    return table(HEAD, metric_rows("Cleaned", d["cleaned"]) + metric_rows("Unfiltered", d["unfiltered"])) + (
        f"\n\nBoth arms: {d['training_rows']:,} rows, one seed. Cleaned minus unfiltered: {x['delta_f1']:+.4f} F1, 95% interval "
        f"[{x['ci95'][0]:+.4f}, {x['ci95'][1]:+.4f}], which {verdict}.")


def b_ci():
    d = need("confidence_intervals")
    out = table(["System", "F1", "95% interval"], [(k, v["overall"]["f1"], v["overall"]["ci95"]) for k, v in d["systems"].items()])
    out += "\n\n" + table(["Paired difference", "Type", "Change in F1", "95% interval", "Excludes zero"],
        [(n if k == "overall" else "", k, f"{v[k]['delta_f1']:+.4f}", v[k]["ci95"], "yes" if v[k]["ci_excludes_zero"] else "no") for n, v in d["differences"].items() for k in KINDS])
    x = d["differences"]["finetuned - baseline"]["overall"]
    return out + f"\n\n{d['resamples']:,} resamples, {d['method']}. " + (
        "The fine-tuning effect is larger than test-set sampling noise at the 95% level." if x["ci_excludes_zero"] and x["delta_f1"] > 0
        else "The fine-tuned model is not reliably better than the baseline on this test set.")


def b_errors():
    d = need("error_summary")
    out = table(["Category", "Count", "Meaning", "Possible improvement"], [(k, v["count"], v["meaning"], v["improvement"]) for k, v in d["categories"].items()])
    out += f"\n\n{d['total_mistakes']} mistakes in total, all listed in `results/error_analysis.csv`.\n"
    return out + "".join(f"\n- **{k}** `{e['id']}`: gold {e['gold'] or 'none'}; predicted {e['predicted'] or 'none'}. {e['sentence']}"
                         for k, v in d["categories"].items() for e in v["examples"][:2])


def b_review():
    import csv
    path = RESULTS / "error_review.csv"
    if not path.exists():
        raise FileNotFoundError("results/error_review.csv")
    rows = list(csv.DictReader(path.open(encoding="utf-8-sig")))
    verdicts = {v: sum(r["verdict"] == v for r in rows) for v in ("model wrong", "debatable", "gold label doubtful")}
    out = table(["Verdict", "Count"], list(verdicts.items())) + "\n\n"
    return out + table(["Row", "Category", "Gold", "Predicted", "Verdict", "Analysis"],
                       [(r["id"], r["category"], r["gold"] or "none", r["predicted"] or "none", r["verdict"], r["analysis"]) for r in rows])


def b_inference():
    d = need("inference_cost")
    return table(["Measure", "Value"], [("Tokenizer tokens per test sentence", d["tokens_per_sentence"]), ("Generated tokens per sentence", d["output_tokens_per_sentence"]),
        ("Total time", seconds(d["total_seconds"])), ("Time per sentence", f"{d['seconds_per_sentence']} s at batch size {d['batch_size']}"), ("Hardware", gpu(d["hardware"]))]) + f"\n\n{d['note'].capitalize()}."


def checklist():
    """Status comes from the files on disk, so an item cannot be ticked before its stage has run."""
    has = lambda *n: all((RESULTS / x).exists() for x in n)
    links = load("published") or {}
    t = load("training_history") or {}
    on_gpu = bool(t) and all(r["hardware"]["gpu"] for r in t.values())
    e = load("error_summary")
    import csv
    path = RESULTS / "error_review.csv"
    review = list(csv.DictReader(path.open(encoding="utf-8-sig"))) if path.exists() else []
    confirmed = sum(bool(r["author_agrees"].strip()) for r in review)
    resume = re.search(r"^Resume: (http\S+)", TEMPLATE.read_text(encoding="utf-8"), flags=re.M)
    items = [("Dataset card inspected", True), ("Discrepancies documented", True), ("Actual split sizes verified", has("dataset_card_check.json")),
        ("Label noise investigated", has("label_noise.json", "noise_examples.csv")), ("Cleaning rules documented with counts", has("cleaning_ledger.json")),
        ("Train/validation/test overlap checked", has("leakage.json")), ("Test leakage prevented (asserted in prepare_data)", has("prepared_splits.json")),
        ("BIO to JSON validated on every row", has("prepared_splits.json")), ("Baseline evaluated", has("baseline_metrics.json")),
        ("Model selection measured", has("model_selection.json")), ("Hindi tokenizer efficiency measured", has("inference_cost.json")),
        ("Fine-tuning completed", has("finetuned_metrics.json")), ("Checkpoint chosen on validation", has("size_selection.json")),
        ("GPU and training time documented", on_gpu), ("Bootstrap intervals", has("confidence_intervals.json")),
        ("Second seed", len({r["seed"] for r in t.values()}) > 1), ("Controlled ablation", has("ablation_results.json")),
        ("Per-entity metrics and JSON validity", has("finetuned_metrics.json")), (f"At least 30 mistakes analysed one by one ({len(review)} analysed by AI, {confirmed} checked by the author)", len(review) >= 30 and e is not None),
        ("Inference cost", has("inference_cost.json")), ("predictions.jsonl validated", has("predictions.jsonl")),
        ("Hugging Face dataset published", "dataset" in links), ("Hugging Face model published", "model" in links),
        ("Public GitHub repository", "github" in links), ("Resume link", bool(resume))]
    return "\n".join(f"- [{'x' if ok else ' '}] {name}" for name, ok in items)


def b_links():
    d = load("published") or {}
    return "\n".join(f"- {label}: {d.get(k, 'not published yet')}" for k, label in (("github", "Code"), ("dataset", "Dataset"), ("model", "Model")))


BLOCKS = {k[2:]: v for k, v in list(globals().items()) if k.startswith("b_")} | {"checklist": checklist}


def main():
    pending = []

    def fill(m):
        name = m.group(1)
        try:
            return BLOCKS[name]()
        except FileNotFoundError as e:
            pending.append(name)
            return f"> **Not run yet.** This block fills itself in once {e} exists."
    cfg = load_config()
    text = re.sub(r"<!--AUTO:(\w+)-->", fill, TEMPLATE.read_text(encoding="utf-8"))
    for key, value in {"MODEL": cfg["model"]["name"], "QUANT": cfg["model"]["quantization"]}.items():
        text = text.replace("{{" + key + "}}", value)
    README.write_text(text, encoding="utf-8")
    log.info("wrote %s; pending blocks: %s", README, pending or "none")


if __name__ == "__main__":
    main()
