"""Percentile bootstrap over test sentences (paired for comparisons)."""
import numpy as np

from src.utils.json_parser import TYPES


def _matrix(per_sentence, kind):
    types = TYPES if kind == "overall" else (kind,)
    return np.array([[sum(s[t][i] for t in types) for i in range(3)] for s in per_sentence], dtype=float)


def _f1(x):
    tp, fp, fn = x[..., 0], x[..., 1], x[..., 2]
    d = 2 * tp + fp + fn
    return np.divide(2 * tp, d, out=np.zeros_like(d), where=d > 0)


def bootstrap(systems, pairs, resamples=10000, seed=42):
    """systems: {name: per-sentence counts}, pairs: [(a, b)] gives F1(b) - F1(a).
    Every system sees the same resampled sentences, so differences are paired."""
    n = len(next(iter(systems.values())))
    assert all(len(s) == n for s in systems.values())
    rng = np.random.default_rng(seed)
    # How often each sentence is drawn in each resample: equivalent to, and cheaper than, indexing
    weights = rng.multinomial(n, np.full(n, 1 / n), size=resamples).astype(float)
    kinds = ("overall", *TYPES)
    point = {s: {k: float(_f1(_matrix(c, k).sum(0))) for k in kinds} for s, c in systems.items()}
    draws = {s: {k: _f1(weights @ _matrix(c, k)) for k in kinds} for s, c in systems.items()}
    ci = lambda x: [round(float(v), 4) for v in np.percentile(x, [2.5, 97.5])]
    out = {"resamples": resamples, "seed": seed, "method": "percentile bootstrap over sentences, 95%",
           "systems": {s: {k: {"f1": round(point[s][k], 4), "ci95": ci(draws[s][k])} for k in kinds} for s in systems},
           "differences": {}}
    for a, b in pairs:
        out["differences"][f"{b} - {a}"] = {k: {
            "delta_f1": round(point[b][k] - point[a][k], 4), "ci95": ci(draws[b][k] - draws[a][k]),
            "share_of_resamples_not_above_zero": round(float((draws[b][k] - draws[a][k] <= 0).mean()), 4),
            "ci_excludes_zero": bool(ci(draws[b][k] - draws[a][k])[0] > 0 or ci(draws[b][k] - draws[a][k])[1] < 0)}
            for k in kinds}
    return out
