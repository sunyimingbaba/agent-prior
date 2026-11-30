"""Compare three selectors on the same frozen panels and globally held-out captions."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

from evaluate import evaluate

HERE = Path(__file__).resolve().parent
REPORTS = HERE.parent
ARCHIVE = REPORTS / "E3_固定问题自然八答的困难奖励验证_20261130"
ROWS = {
    "98": REPORTS / "E3_双收益回答对的偏好训练_20261127/validation98/fresh98/inputs/rows.json",
    "118": REPORTS / "E3_困难奖励跨图跨措辞校准_20261127/followup_pool/inputs/rows.json",
}
sys.path.insert(0, str(REPORTS / "E3_困难奖励跨图跨措辞校准_20261127/code"))
from reward import redistribute


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def save(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def reciprocal_ranks(sims, positive_ids, negative_ids):
    negatives = sims[:, negative_ids]
    result = np.empty((len(sims), len(positive_ids)))
    for j, col in enumerate(positive_ids):
        above = (negatives > sims[:, col, None]).sum(1)
        tied = (negatives == sims[:, col, None]).sum(1)
        result[:, j] = [np.mean(1 / np.arange(k+1, k+t+2)) for k, t in zip(above, tied)]
    return result


def load_panel(tag, feature_dir, score_dir, bank):
    rows = read(ROWS[tag])
    archive = read(ARCHIVE / "indices" / f"scores_{tag}.json")
    raw = read(ARCHIVE / "indices" / f"trajectories_{tag}.json")
    meta = read(feature_dir / f"{tag}.json")
    assert meta["rows_sha256"] == digest(ROWS[tag])
    assert meta["npz_sha256"] == digest(feature_dir / f"{tag}.npz")
    with np.load(feature_dir / f"{tag}.npz") as data:
        np.testing.assert_array_equal(data["images"], [r["image"] for r in rows])
        np.testing.assert_array_equal(data["rgb"], [r["rgb_sha256"] for r in rows])
        ids = data["caption_ids"]
        np.testing.assert_array_equal(ids, [r["native_ids"] for r in rows])
        np.testing.assert_array_equal(data["text"], bank[ids])
        sims = data["visual"].astype(np.float64) @ bank.astype(np.float64).T
    scores = []
    for row in rows:
        name = row["image"]
        path = score_dir / tag / (name + ".json")
        assert digest(path) == archive["files"][name]
        s = read(path)
        assert (s["image"], s["rgb"], s["pair"], s["side"], s["source"], s["lock"]) == (
            name, row["rgb_sha256"], row["pair"], row["side"], raw["files"][name], archive["lock"])
        scores.append(s)
    return dict(rows=rows, ids=ids, sims=sims, scores=scores)


def strict_and_admissible(row, score, sims, even, hidden):
    base = np.array(score["r2"])
    neg = ~even
    neg[row["native_ids"]] = False
    original = reciprocal_ranks(sims, row["alt_ids"], neg)
    np.testing.assert_array_equal(original, score["rr"])
    neg[hidden] = False
    alt = [i for i in row["alt_ids"] if not hidden[i]]
    rr = reciprocal_ranks(sims, alt, neg)
    scores = np.array(score["text_scores"])[:, :4]
    ab = scores[:, ::2] - scores[:, 1::2]
    hits = ab > 0
    weakest = ab.min(axis=1)
    count = hits.sum(axis=1)
    top = base == base.max()
    eligible = count * top.sum() > count[top].sum()
    signal = np.where(eligible | top, weakest, weakest.min())
    r2 = int(base.argmax())
    strict = int(redistribute(base, signal, rr).argmax())
    allowed = np.flatnonzero((hits | ~hits[strict]).all(axis=1) & (weakest >= weakest[strict]))
    if r2 != strict:
        allowed = np.array([strict])
    assert strict in allowed
    return r2, strict, allowed


def gold_mask(owners, caption_ids):
    return (owners[:, :, None] == caption_ids[None, None, :]).any(axis=1)


def mean_recall(sims, gold):
    return float(np.mean([v.mean() for v in evaluate(sims, gold).values()]))


def choose(panel, reference, even, hidden):
    decisions = []
    for i, (row, score) in enumerate(zip(panel["rows"], panel["scores"])):
        sims = panel["sims"][i]
        r2, strict, allowed = strict_and_admissible(row, score, sims, even, hidden)
        final = strict
        improvement = 0.0
        if len(allowed) > 1:
            owners = np.concatenate([reference["ids"], panel["ids"][i:i+1]])
            caption_ids = np.unique(owners)
            caption_ids = caption_ids[~hidden[caption_ids]]
            mask = gold_mask(owners, caption_ids)
            assert mask.any(axis=1).all() and mask.any(axis=0).all()
            gallery = np.concatenate([reference["sims"][:, 0, :][:, caption_ids], sims[0:1, caption_ids]])
            values = {}
            for slot in allowed:
                gallery[-1] = sims[slot, caption_ids]
                values[int(slot)] = mean_recall(gallery, mask)
            highest = max(values.values())
            if highest > values[strict] + 1e-12:
                final = next(k for k, v in values.items() if v >= highest - 1e-12)
                improvement = values[final] - values[strict]
        decisions.append(dict(image=row["image"], pair=row["pair"], R2=r2, strict=strict, new=final,
                              admissible=allowed.tolist(), visible_mR_gain=improvement))
    return decisions


def heldout(panel, decisions, hidden):
    from paired import summarize
    ids = np.unique(panel["ids"])
    ids = ids[hidden[ids]]
    mask = gold_mask(panel["ids"], ids)
    ix = np.arange(len(mask))
    sims, details = {}, {}
    texts = np.array([s["text_scores"] for s in panel["scores"]])
    for arm in ("R2", "strict", "new"):
        slots = np.array([d[arm] for d in decisions])
        sims[arm] = panel["sims"][ix, slots][:, ids]
        selected = texts[ix, slots]
        margins = selected[:, 4::2] - selected[:, 5::2]
        details[arm] = (margins > 0).reshape(len(ix), 2, 2).mean(axis=2)
    return dict(images=len(ix), valid_i2t=int(mask.any(axis=1).sum()), text_queries=len(ids),
                hidden_caption_ids=ids.tolist(),
                strict_changes=sum(d["strict"] != d["R2"] for d in decisions),
                new_changes=sum(d["new"] != d["strict"] for d in decisions),
                paired=summarize(sims, mask, [d["pair"] for d in decisions], details))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("features", type=Path)
    parser.add_argument("scores", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    with np.load(args.features / "bank.npz") as bank:
        even = bank["even"]
        panels = {k: load_panel(k, args.features, args.scores, bank["features"]) for k in ROWS}
    ids = np.concatenate([p["ids"] for p in panels.values()])
    hidden = np.zeros_like(even)
    hidden[ids] = True
    hidden[even] = False
    hidden[ids[:, 0]] = False
    assert set(r["rgb_sha256"] for r in panels["98"]["rows"]).isdisjoint(
        r["rgb_sha256"] for r in panels["118"]["rows"])
    choices = {tag: choose(panels[tag], panels[other], even, hidden)
               for tag, other in (("98", "118"), ("118", "98"))}
    save(args.output / "selection.json", choices)
    results = {tag: heldout(panels[tag], choices[tag], hidden) for tag in panels}
    save(args.output / "summary.json", results)


if __name__ == "__main__":
    main()
