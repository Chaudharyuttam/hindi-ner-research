"""Exact and normalised duplicate detection within and across splits."""
import re
import unicodedata
from collections import Counter

_DROP = dict.fromkeys(map(ord, "\u200b\u200c\u200d\ufeff"), None)   # zero-width characters


def exact_key(row):
    return " ".join(map(str, row["tokens"]))


def normal_key(row):
    """For comparison only, never for output: NFC, no zero-width characters, punctuation (danda
    included) or symbols, lower case, single spaces. Vowel signs are marks (M*) and are kept."""
    s = unicodedata.normalize("NFC", exact_key(row)).translate(_DROP).lower()
    s = "".join(" " if unicodedata.category(c)[0] in "PS" else c for c in s)
    return re.sub(r"\s+", " ", s).strip() or exact_key(row)


def leakage_report(splits):
    """splits: {name: rows}. Counts for both key types."""
    report = {}
    for kind, fn in (("exact", exact_key), ("normalized", normal_key)):
        counts = {name: Counter(fn(r) for r in rows) for name, rows in splits.items()}
        within = {n: {"rows": sum(c.values()), "unique": len(c), "redundant_rows": sum(c.values()) - len(c)}
                  for n, c in counts.items()}
        cross, names = {}, list(splits)
        for i, a in enumerate(names):
            for b in names[i + 1:]:
                shared = counts[a].keys() & counts[b].keys()
                cross[f"{a}|{b}"] = {"shared_sentences": len(shared),
                                     f"{a}_rows": sum(counts[a][k] for k in shared),
                                     f"{b}_rows": sum(counts[b][k] for k in shared)}
        report[kind] = {"within": within, "cross": cross}
    return report
