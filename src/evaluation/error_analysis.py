"""Sort every mistake into one category. Rules run in this order and the first match wins."""
import csv
import difflib
import unicodedata
from collections import Counter, defaultdict

from src.utils.json_parser import strict_problems

CATEGORIES = {
    "json_generation": ("Output breaks the format and nothing usable was recovered.",
                        "Constrained decoding against the JSON schema."),
    "ambiguous_name": ("Right span, wrong type, and the name itself takes several types in the training data.",
                       "Add context-contrasting examples of the same name; adjudicate labels of such names."),
    "type_confusion": ("Right span, wrong type.", "Up-weight the confused type, or re-check its silver labels."),
    "spelling_variant": ("The model re-spelled the entity (nukta, vowel sign, transliteration) instead of copying it.",
                         "Constrain entity text to substrings of the input, or snap to the closest substring."),
    "multiword_boundary": ("Overlapping span, and the gold entity has three or more words.",
                           "Add long organisation names; filter partial annotations harder."),
    "boundary": ("Overlapping span for a short entity.", "Filter silver rows with boundary faults harder."),
    "missed_entity": ("Gold entity with no related prediction.", "Reduce unlabelled entities in training rows."),
    "false_positive": ("Prediction with no related gold entity.", "Add entity-free sentences and hard negatives."),
}


def ambiguous_surfaces(train_rows, min_count=5, minority=0.10):
    """Names whose less frequent types make up at least 10% of their training mentions."""
    kinds = defaultdict(Counter)
    for r in train_rows:
        for e in r["entities"]:
            kinds[e["text"]][e["type"]] += 1
    return {s for s, c in kinds.items() if sum(c.values()) >= min_count
            and 1 - c.most_common(1)[0][1] / sum(c.values()) >= minority}


def _similar(a, b):
    if unicodedata.normalize("NFC", a) == unicodedata.normalize("NFC", b):
        return True
    return len(a.split()) == len(b.split()) and difflib.SequenceMatcher(None, a, b).ratio() >= 0.8


def _minus(a, b):
    """Multiset difference on (text, type), keeping order."""
    left, out = Counter((e["text"], e["type"]) for e in b), []
    for e in a:
        k = (e["text"], e["type"])
        if left[k]:
            left[k] -= 1
        else:
            out.append(e)
    return out


def errors_in(example, raw, pred, ambiguous):
    """[(category, gold or None, prediction or None)] for one sentence. Paired mistakes count once."""
    gold, pred = _minus(example["entities"], pred), _minus(pred, example["entities"])
    if strict_problems(raw) and not pred and gold:
        return [("json_generation", g, None) for g in gold]
    out = []

    def pair(test, name):
        for g in list(gold):
            for p in list(pred):
                if test(g, p):
                    out.append((name(g), g, p))
                    gold.remove(g)
                    pred.remove(p)
                    break
    pair(lambda g, p: g["text"] == p["text"], lambda g: "ambiguous_name" if g["text"] in ambiguous else "type_confusion")
    pair(lambda g, p: p["text"] not in example["text"] and _similar(g["text"], p["text"]), lambda g: "spelling_variant")
    pair(lambda g, p: set(g["text"].split()) & set(p["text"].split()),
         lambda g: "multiword_boundary" if len(g["text"].split()) >= 3 else "boundary")
    return out + [("missed_entity", g, None) for g in gold] + [("false_positive", None, p) for p in pred]


def analyse(examples, raws, preds, train_rows, csv_path):
    ambiguous = ambiguous_surfaces(train_rows)
    rows = [(e, cat, g, p) for e, raw, pred in zip(examples, raws, preds) for cat, g, p in errors_in(e, raw, pred, ambiguous)]
    show = lambda x: "" if x is None else f"{x['text']} [{x['type']}]"
    with open(csv_path, "w", encoding="utf-8-sig", newline="") as f:      # BOM: Excel then shows Hindi correctly
        w = csv.writer(f)
        w.writerow(["id", "category", "gold", "predicted", "sentence", "reviewer_note"])
        w.writerows([e["id"], c, show(g), show(p), e["text"], ""] for e, c, g, p in rows)
    summary = {}
    for cat, (why, fix) in CATEGORIES.items():
        hits = [r for r in rows if r[1] == cat]
        summary[cat] = {"count": len(hits), "meaning": why, "improvement": fix,
                        "examples": [{"id": e["id"], "gold": show(g), "predicted": show(p), "sentence": e["text"]}
                                     for e, _, g, p in hits[:3]]}
    return {"total_mistakes": len(rows), "categories": summary}
