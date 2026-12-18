"""Detectors for machine-annotation noise.

A flag means "suspicious", not "wrong". Structural detectors read one row. Lexicon detectors compare
a row with how the same surface form is labelled across the whole training split.
"""
import unicodedata
from collections import Counter, defaultdict

from src.data.bio_to_json import bio_to_spans, bio_violations

# Postpositions, conjunctions and copulas. They occur inside names, but a Hindi name should not start
# or end with one. Label projection through word alignment readily drags them in.
FUNCTION_WORDS = set("ने को से में का के की पर और तथा एवं या है हैं था थे थी भी ही तो कि".split())

DETECTORS = ["invalid_bio", "boundary_edge", "missing_entity", "partial_entity",
             "false_positive", "type_inconsistent"]


def _is_punct(token):
    return all(unicodedata.category(c)[0] in "PS" for c in token)


def boundary_edge(tokens, spans):
    """Spans that start or end on a function word or bare punctuation. A closing bracket is fine
    when its opening bracket is inside the same span."""
    out = []
    for s, e, t in spans:
        first, last = tokens[s], tokens[e - 1]
        closes = last in ")]" and any(b in tokens[s:e] for b in "([")
        if first in FUNCTION_WORDS or last in FUNCTION_WORDS or _is_punct(first) or (_is_punct(last) and not closes):
            out.append((s, e, t))
    return out


class Lexicon:
    """Corpus-wide labelling behaviour of each entity surface form of up to `lexicon_max_ngram` tokens."""

    def __init__(self, rows, cfg):
        self.n, self.cfg = cfg["lexicon_max_ngram"], cfg
        self.types = defaultdict(Counter)
        for r in rows:
            for s, e, t in bio_to_spans(r["tags"]):
                if e - s <= self.n:
                    self.types[" ".join(r["tokens"][s:e])][t] += 1
        self.unlabelled = Counter()
        for r in rows:
            for surface, _, _, status in self.occurrences(r):
                if status in ("none", "partial"):
                    self.unlabelled[surface] += 1
        self.strong, self.weak, self.major = set(), set(), {}
        for surface, kinds in self.types.items():
            labelled = sum(kinds.values())
            total = labelled + self.unlabelled[surface]
            if total < cfg["lexicon_min_count"]:
                continue                                    # rare names can never be flagged
            if labelled / total >= cfg["strong_label_rate"]:
                self.strong.add(surface)
            if labelled / total <= cfg["weak_label_rate"]:
                self.weak.add(surface)
            top, n = kinds.most_common(1)[0]
            if labelled >= cfg["lexicon_min_count"] and n / labelled >= cfg["type_majority"]:
                self.major[surface] = top

    def occurrences(self, row, vocabulary=None):
        """(surface, start, end, status): exact = labelled as is, nested = inside a longer entity
        (legitimate), partial = overlaps one otherwise, none = wholly unlabelled."""
        vocabulary = self.types if vocabulary is None else vocabulary
        tokens = row["tokens"]
        spans = [(s, e) for s, e, _ in bio_to_spans(row["tags"])]
        for i in range(len(tokens)):
            for j in range(i + 1, min(i + self.n, len(tokens)) + 1):
                surface = " ".join(tokens[i:j])
                if surface not in vocabulary:
                    continue
                if (i, j) in spans:
                    status = "exact"
                elif any(s <= i and j <= e for s, e in spans):
                    status = "nested"
                elif any(s < j and i < e for s, e in spans):
                    status = "partial"
                else:
                    status = "none"
                yield surface, i, j, status

    def flags(self, row):
        out = defaultdict(list)
        for surface, i, j, status in self.occurrences(row, self.strong):
            if status == "none":
                out["missing_entity"].append(surface)
            elif status == "partial":
                out["partial_entity"].append(surface)
        for s, e, t in bio_to_spans(row["tags"]):
            surface = " ".join(row["tokens"][s:e])
            if surface in self.weak:
                out["false_positive"].append(f"{surface} [{t}]")
            if self.major.get(surface, t) != t:
                out["type_inconsistent"].append(f"{surface} [{t}, usually {self.major[surface]}]")
        return out


def row_flags(row, lexicon):
    """{detector: [evidence]} for one well-formed row."""
    out = dict(lexicon.flags(row))
    spans = bio_to_spans(row["tags"])
    bad = bio_violations(row["tags"])
    if bad:
        out["invalid_bio"] = [f"{row['tokens'][i]} [{row['tags'][i]} at token {i}]" for i in bad]
    edges = boundary_edge(row["tokens"], spans)
    if edges:
        out["boundary_edge"] = [f"{' '.join(row['tokens'][s:e])} [{t}]" for s, e, t in edges]
    return out
