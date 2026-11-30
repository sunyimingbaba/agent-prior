"""Paired uncertainty with a fixed retrieval gallery and resampled natural image pairs."""
import numpy as np

from evaluate import evaluate


RECALLS = tuple(f"{direction}_R{k}" for direction in ("I2T", "T2I") for k in (1, 5, 10))
METRICS = (*RECALLS, "DE", "FG", "mR")
ARMS = ("R2", "strict", "new")
DRAW_COUNT = 20_000
BOOTSTRAP_SEED = 281128


def _averages(totals, counts):
    ratios = np.divide(totals, counts, out=np.full_like(totals, np.nan), where=counts > 0)
    overall = ratios[..., :6].mean(axis=-1, keepdims=True)
    return np.concatenate((ratios, overall), axis=-1)


def _intervals(point, draws):
    result = {}
    for j, metric in enumerate(METRICS):
        usable = draws[:, j]
        usable = usable[np.isfinite(usable)]
        endpoints = np.quantile(usable, [0.025, 0.975]).tolist()
        result[metric] = {"mean": float(point[j]), "ci": endpoints, "valid_draws": int(usable.size)}
    return result


def summarize(simulations, gold, pairs, details):
    """Summarize R2, strict R3 and the new selector, in units of 0–1.

    Directional recalls retain equally weighted queries in the full-sample
    estimate. Each caption's bootstrap weight is the average multiplicity of
    its positive images. Scores and candidate galleries stay fixed.
    """
    gold = np.asarray(gold)
    pairs = np.asarray(pairs)
    if gold.ndim != 2 or pairs.shape != (gold.shape[0],):
        raise ValueError("gold must be image by caption, with one pair label per image")
    if not np.isin(gold, (0, 1)).all() or not np.any(gold):
        raise ValueError("gold must be binary and contain at least one positive pair")
    if set(simulations) != set(ARMS) or set(details) != set(ARMS):
        raise ValueError(f"expected arm keys {ARMS}")

    gold = gold.astype(bool, copy=False)
    image_count = len(gold)
    valid_images = gold.any(axis=1)
    valid_captions = gold.any(axis=0)
    # Each unique caption contributes a total weight of one, split across its
    # positive images so that shared captions are sampled with their owners.
    positive_owners = gold[:, valid_captions]
    ownership = positive_owners / positive_owners.sum(axis=0)
    per_image_counts = np.column_stack(
        (np.repeat(valid_images[:, None], 3, axis=1),
         np.repeat(ownership.sum(axis=1, keepdims=True), 3, axis=1),
         np.ones((image_count, 2)))
    )
    groups, group_idx = np.unique(pairs, return_inverse=True)
    cluster_count = len(groups)
    group_counts = np.zeros((cluster_count, 8))
    np.add.at(group_counts, group_idx, per_image_counts)
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    weights = rng.multinomial(cluster_count, np.full(cluster_count, 1 / cluster_count),
                              size=DRAW_COUNT).astype(float)
    draw_counts = weights @ group_counts
    points, draws = {}, {}

    for arm in ARMS:
        recall = evaluate(simulations[arm], gold)
        per_image = np.zeros((image_count, 8))
        per_image[valid_images, :3] = np.column_stack([recall[k] for k in RECALLS[:3]])
        per_image[:, 3:6] = ownership @ np.column_stack([recall[k] for k in RECALLS[3:]])
        decisions = np.asarray(details[arm], dtype=float)
        if decisions.shape != (image_count, 2) or not np.all((decisions >= 0) & (decisions <= 1)):
            raise ValueError("details must have one finite DE and FG score in [0, 1] per image")
        per_image[:, 6:] = decisions
        group_totals = np.zeros_like(group_counts)
        np.add.at(group_totals, group_idx, per_image)
        points[arm] = _averages(group_totals.sum(axis=0), group_counts.sum(axis=0))
        draws[arm] = _averages(weights @ group_totals, draw_counts)

    contrasts = {}
    for newer, reference in (("new", "strict"), ("new", "R2"), ("strict", "R2")):
        contrasts[f"{newer}-{reference}"] = _intervals(points[newer] - points[reference],
                                                        draws[newer] - draws[reference])
    return {
        "levels": {arm: _intervals(points[arm], draws[arm]) for arm in ARMS},
        "contrasts": contrasts,
        "bootstrap": {"draws": DRAW_COUNT, "seed": BOOTSTRAP_SEED, "pairs": cluster_count,
                      "gallery_images": image_count, "gallery_captions": int(gold.shape[1]),
                      "valid_images": int(valid_images.sum()), "valid_captions": int(valid_captions.sum())},
    }
