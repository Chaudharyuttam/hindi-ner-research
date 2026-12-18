"""Entity-level exact-match scoring and format validity.

Matching: within one sentence, (text, type) pairs are compared as multisets. The text must be
identical, with no normalisation. The output format has no offsets, so a repeated entity counts once
per mention: gold [A, A] against predicted [A] is one true positive and one false negative.
Unparseable output predicts nothing, so every gold entity in it is a false negative. It is never skipped.
"""
from collections import Counter

from src.utils.json_parser import TYPES, recover_entities, strict_problems


def sentence_counts(gold, pred):
    """{type: [tp, fp, fn]} for one sentence."""
    g = Counter((e["text"], e["type"]) for e in gold)
    p = Counter((e["text"], e["type"]) for e in pred)
    out = {t: [0, 0, 0] for t in TYPES}
    for key in g.keys() | p.keys():
        tp = min(g[key], p[key])
        for i, n in enumerate((tp, p[key] - tp, g[key] - tp)):
            out[key[1]][i] += n
    return out


def prf(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return {"precision": round(p, 4), "recall": round(r, 4), "f1": round(2 * p * r / (p + r) if p + r else 0.0, 4),
            "tp": tp, "fp": fp, "fn": fn}


def aggregate(per_sentence):
    total = {t: [sum(s[t][i] for s in per_sentence) for i in range(3)] for t in TYPES}
    out = {t: prf(*total[t]) for t in TYPES}
    out["overall"] = prf(*(sum(total[t][i] for t in TYPES) for i in range(3)))
    return out


def score(examples, raws):
    """Full metric set. Headline scores use recovered output; `strict` counts any format fault as
    an empty prediction."""
    assert len(examples) == len(raws), "one output per example is required"
    preds = [recover_entities(r) for r in raws]
    problems = [strict_problems(r) for r in raws]
    per = [sentence_counts(e["entities"], p) for e, p in zip(examples, preds)]
    strict = [sentence_counts(e["entities"], [] if bad else p) for e, p, bad in zip(examples, preds, problems)]
    n_pred = sum(map(len, preds))
    invented = sum(x["text"] not in e["text"] for e, p in zip(examples, preds) for x in p)
    result = {
        "sentences": len(examples), "metrics": aggregate(per), "strict_metrics": aggregate(strict),
        "json_validity": {"invalid_outputs": sum(map(bool, problems)),
                          "invalid_pct": round(100 * sum(map(bool, problems)) / max(sum(bool(e["text"].strip()) for e in examples), 1), 2),
                          "problems": dict(Counter(x for p in problems for x in p))},
        "predicted_entities": n_pred,
        "entities_not_verbatim_in_sentence_pct": round(100 * invented / max(n_pred, 1), 2)}
    return result, preds, per
