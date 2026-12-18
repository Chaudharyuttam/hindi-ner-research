"""Cleaning rules, applied in order with a ledger of what each removed.

Principle: rows are selected, labels are never rewritten. With ~1M silver rows and a budget of a few
thousand, discarding a doubtful row is cheaper and easier to defend than guessing its correct label.
"""
from collections import Counter, defaultdict

from src.data.leakage_check import normal_key
from src.data.load_dataset import malformed_reason
from src.data.noise import DETECTORS, Lexicon, row_flags

REASONS = {
    "malformed": "Empty, misaligned or unknown-tag rows have no defined target.",
    "overlap_with_test": "Any training row whose normalised sentence is in test would leak the evaluation.",
    "overlap_with_validation": "Validation must be unseen for checkpoint selection to mean anything.",
    "length": "Fragments carry no context; very long rows dominate GPU memory. Practical, not a noise claim.",
    "conflicting_duplicates": "The same sentence carries different labels and no version has a majority.",
    "duplicates": "One copy per normalised sentence (the majority labelling), so repeats are not over-weighted.",
    "invalid_bio": "An I- tag that continues nothing shows the projected span was broken.",
    "boundary_edge": "A name starting or ending on a postposition or punctuation is a typical alignment error.",
    "missing_entity": "A surface form labelled almost always elsewhere is unlabelled here.",
    "partial_entity": "Such a surface form is only partly covered by the label here.",
    "false_positive": "A surface form almost never labelled elsewhere is labelled here.",
    "type_inconsistent": "The type contradicts a near-unanimous corpus-wide type.",
}


def _example(row, why):
    return {"id": row["id"], "why": why, "before": " ".join(f"{t}/{g}" if g != "O" else str(t)
            for t, g in zip(row["tokens"], row["tags"])), "after": "row removed"}


class Ledger:
    def __init__(self, rows):
        self.start, self.rules = len(rows), []

    def drop(self, rows, name, reason_of):
        kept, examples = [], []
        for r in rows:
            why = reason_of(r)
            if why:
                if len(examples) < 3:
                    examples.append(_example(r, why))
            else:
                kept.append(r)
        self.rules.append({"rule": name, "reason": REASONS[name], "removed": len(rows) - len(kept),
                           "remaining": len(kept), "examples": examples})
        return kept


def safe_pool(train, validation, test, cfg, ledger):
    """Steps BOTH ablation arms need: usable rows, no leakage, trainable length."""
    test_keys = {normal_key(r) for r in test}
    val_keys = {normal_key(r) for r in validation}
    rows = ledger.drop(train, "malformed", malformed_reason)
    rows = ledger.drop(rows, "overlap_with_test", lambda r: normal_key(r) in test_keys and "sentence also in test")
    rows = ledger.drop(rows, "overlap_with_validation", lambda r: normal_key(r) in val_keys and "sentence also in validation")
    return ledger.drop(rows, "length", lambda r: not cfg["min_tokens"] <= len(r["tokens"]) <= cfg["max_tokens"]
                       and f"{len(r['tokens'])} tokens")


def clean(rows, cfg, ledger):
    """Label-quality rules: this is the only thing the ablation switches off.
    Returns (kept rows, noise summary, [(flagged row, evidence)])."""
    labellings = defaultdict(Counter)
    for r in rows:
        labellings[normal_key(r)][tuple(r["tags"])] += 1
    winner = {}
    for key, c in labellings.items():
        top = c.most_common(2)
        winner[key] = None if len(top) == 2 and top[0][1] == top[1][1] else top[0][0]
    rows = ledger.drop(rows, "conflicting_duplicates",
                       lambda r: winner[normal_key(r)] is None and "copies disagree with no majority")
    seen = set()

    def duplicate(r):
        key = normal_key(r)
        if tuple(r["tags"]) != winner[key]:
            return "minority labelling of a repeated sentence"
        if key in seen:
            return "repeat of an earlier row"
        seen.add(key)
        return None
    rows = ledger.drop(rows, "duplicates", duplicate)

    lexicon = Lexicon(rows, cfg)                       # built once, so rule order cannot change it
    flags = {r["id"]: row_flags(r, lexicon) for r in rows}
    prevalence = {d: sum(d in f for f in flags.values()) for d in DETECTORS}
    examined, base = rows, len(rows)
    for d in DETECTORS:
        rows = ledger.drop(rows, d, lambda r: "; ".join(flags[r["id"]].get(d, [])[:3]))
    flagged = [(r, flags[r["id"]]) for r in examined if flags[r["id"]]]
    return rows, {"rows_examined": base, "rows_flagged": prevalence,
                  "rows_flagged_by_any": sum(bool(f) for f in flags.values()),
                  "lexicon": {"surfaces": len(lexicon.types), "strong": len(lexicon.strong),
                              "weak": len(lexicon.weak)}}, flagged
