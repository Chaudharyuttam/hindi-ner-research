"""BIO tags -> spans -> the required JSON entities."""
LABELS = ["O", "B-PER", "I-PER", "B-ORG", "I-ORG", "B-LOC", "I-LOC"]   # order in naamapadam.py


def bio_violations(tags):
    """Positions where an I-X does not continue a B-X or I-X."""
    bad, prev = [], "O"
    for i, tag in enumerate(tags):
        if tag.startswith("I-") and prev[2:] != tag[2:]:
            bad.append(i)
        prev = tag
    return bad


def bio_to_spans(tags):
    """(start, end_exclusive, type). An orphan I-X opens a new entity, as conlleval does, so a
    tagged token is never silently lost. B-X always opens one, which keeps neighbours apart."""
    spans, start, kind = [], None, None
    for i, tag in enumerate(list(tags) + ["O"]):
        prefix, _, t = tag.partition("-")
        if start is not None and (prefix != "I" or t != kind):
            spans.append((start, i, kind))
            start = None
        if prefix == "B" or (prefix == "I" and start is None):
            start, kind = i, t
    return spans


def to_example(row):
    """The dataset has tokens only, so the sentence is their space-join. Entity strings are the
    same join over a span, hence always verbatim substrings. Every mention is kept, in order."""
    tokens = row["tokens"]
    return {"id": row["id"], "text": " ".join(tokens), "tokens": tokens, "ner_tags": row["tags"],
            "entities": [{"text": " ".join(tokens[s:e]), "type": t}
                         for s, e, t in bio_to_spans(row["tags"])]}
