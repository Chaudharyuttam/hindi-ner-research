"""Descriptive statistics per split."""
from collections import Counter

import numpy as np

from src.data.bio_to_json import bio_to_spans, bio_violations
from src.data.load_dataset import malformed_reason


def split_stats(rows):
    malformed = Counter(filter(None, map(malformed_reason, rows)))
    good = [r for r in rows if malformed_reason(r) is None]
    lengths = np.array([len(r["tokens"]) for r in good] or [0])
    types, widths, per_row, tags = Counter(), Counter(), Counter(), Counter()
    bad_rows = bad_tags = 0
    for r in good:
        spans = bio_to_spans(r["tags"])
        types.update(t for _, _, t in spans)
        widths.update(min(e - s, 6) for s, e, _ in spans)
        per_row[min(len(spans), 6)] += 1
        tags.update(r["tags"])
        v = len(bio_violations(r["tags"]))
        bad_rows += v > 0
        bad_tags += v
    n_entities, n_tokens = sum(types.values()), sum(tags.values())
    return {
        "rows": len(rows), "malformed": dict(malformed),
        "tokens_per_sentence": {"mean": round(float(lengths.mean()), 2), "median": float(np.median(lengths)),
                                "p95": round(float(np.percentile(lengths, 95)), 1), "max": int(lengths.max())},
        "entities": n_entities, "entities_by_type": dict(types),
        "entity_share_by_type": {k: round(v / max(n_entities, 1), 4) for k, v in types.items()},
        "entity_length_tokens": {("6+" if k == 6 else str(k)): v for k, v in sorted(widths.items())},
        "entities_per_sentence": {("6+" if k == 6 else str(k)): v for k, v in sorted(per_row.items())},
        "sentences_without_entities_pct": round(100 * per_row[0] / max(len(good), 1), 2),
        "tag_counts": dict(tags), "O_token_pct": round(100 * tags["O"] / max(n_tokens, 1), 2),
        "invalid_bio_rows": bad_rows, "invalid_bio_tags": bad_tags}
