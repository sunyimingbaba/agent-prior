"""Per-query bidirectional retrieval recall with uniform tie breaking."""
from math import comb

import numpy as np


def _recalls(scores, positives):
    valid_queries = positives.any(axis=1)
    if not valid_queries.all():
        scores = scores[valid_queries]
        positives = positives[valid_queries]
    if not len(scores):
        return {k: np.empty(0, dtype=float) for k in (1, 5, 10)}

    floor = -np.inf if scores.dtype.kind == "f" else np.iinfo(scores.dtype).min
    best = np.max(scores, axis=1, where=positives, initial=floor)[:, None]
    above = np.count_nonzero(scores > best, axis=1)
    tied = scores == best
    total = np.count_nonzero(tied, axis=1)
    negatives = total - np.count_nonzero(tied & positives, axis=1)

    results = {}
    for k in (1, 5, 10):
        slots = k - above
        hits = (slots > negatives).astype(float)
        # Only a partial tie block can have a nontrivial hit probability.
        for i in np.flatnonzero((slots > 0) & (slots <= negatives)):
            ways = comb(total[i], slots[i])
            misses = comb(negatives[i], slots[i])
            hits[i] = (ways - misses) / ways
        results[k] = hits
    return results


def evaluate(sim, gold):
    """Return six 0–1 recall arrays for rows (I2T) and columns (T2I).

    The input matrices must both be image-by-caption. A query contributes a
    hit when any of its positives is in the first k. Queries with no positive
    are omitted in their original order, but remain candidates for the other
    direction. Equal scores are evaluated over all uniformly ordered ties.
    """
    scores = np.asarray(sim)
    matches = np.asarray(gold)
    if scores.ndim != 2 or matches.shape != scores.shape:
        raise ValueError("sim and gold must have the same 2-D shape")
    if scores.dtype.kind not in "fiu" or np.isnan(scores).any():
        raise ValueError("sim must contain real scores without NaNs")
    if matches.dtype != bool:
        if not np.isin(matches, (0, 1)).all():
            raise ValueError("gold must be a boolean or binary mask")
        matches = matches.astype(bool)

    return {
        f"{direction}_R{k}": hits
        for direction, values, mask in (
            ("I2T", scores, matches),
            ("T2I", scores.T, matches.T),
        )
        for k, hits in _recalls(values, mask).items()
    }
