"""Measure each previously selected replacement within a fixed strict-R3 gallery."""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from evaluate import evaluate
from select_and_evaluate import HERE, ROWS, digest, gold_mask, load_panel, read, save


def retrieval(matrix, gold):
    recalls = {name: float(per_query.mean()) for name, per_query in evaluate(matrix, gold).items()}
    return {"mR": float(np.mean(list(recalls.values()))), **recalls}


def subtract(lhs, rhs):
    return {name: value - rhs[name] for name, value in lhs.items()}


def direction(value):
    if abs(value) < 1e-12:
        return "zero"
    return "positive" if value > 0 else "negative"


def detail_values(margins):
    correct = (margins[:, ::2] > margins[:, 1::2]).mean(axis=1)
    return dict(zip(("DE", "FG"), map(float, correct)))


def panel_diagnosis(panel, choices, hidden, previous):
    n = len(choices)
    assert [r["image"] for r in panel["rows"]] == [d["image"] for d in choices]
    strict = np.array([d["strict"] for d in choices])
    new = np.array([d["new"] for d in choices])
    changed = np.flatnonzero(strict != new)
    assert len(changed) == previous["new_changes"]
    indices = np.arange(n)
    words = np.unique(panel["ids"])
    all_details = np.asarray([v["text_scores"] for v in panel["scores"]])[:, :, 4:].reshape(n, 8, 2, 4)
    cases = {}
    for i in changed:
        name = choices[i]["image"]
        cases[name] = dict(strict_slot=int(strict[i]), new_slot=int(new[i]), pair=choices[i]["pair"],
                           selection_reference_visible_gain=choices[i]["visible_mR_gain"],
                           detail_change=subtract(detail_values(all_details[i, new[i]]),
                                                  detail_values(all_details[i, strict[i]])))

    joint = {}
    for subset, ids in (("visible", words[~hidden[words]]), ("heldout", words[hidden[words]])):
        gold = gold_mask(panel["ids"], ids)
        base = panel["sims"][indices, strict][:, ids]
        later = panel["sims"][indices, new][:, ids]
        original = retrieval(base, gold)
        difference = subtract(retrieval(later, gold), original)
        if subset == "heldout":
            np.testing.assert_array_equal(ids, previous["hidden_caption_ids"])
            for metric, value in difference.items():
                np.testing.assert_allclose(value, previous["paired"]["contrasts"]["new-strict"][metric]["mean"],
                                           atol=1e-12, rtol=0)
        single_totals = Counter()
        for i in changed:
            copy = base.copy()
            copy[i] = later[i]
            delta = subtract(retrieval(copy, gold), original)
            cases[choices[i]["image"]][subset] = delta
            single_totals.update(delta)
        joint[subset] = dict(new_minus_strict=difference, sum_individual=dict(single_totals))

    signs = ("positive", "zero", "negative")
    cross = {visible: {held: 0 for held in signs} for visible in signs}
    held_r1 = {direction_name: {sign: 0 for sign in signs} for direction_name in ("I2T_R1", "T2I_R1")}
    for case in cases.values():
        cross[direction(case["visible"]["mR"])][direction(case["heldout"]["mR"])] += 1
        for direction_name in held_r1:
            held_r1[direction_name][direction(case["heldout"][direction_name])] += 1
    return dict(images=n, changed=len(changed), cross_visible_by_heldout_mR=cross,
                heldout_single_replacement_R1_signs=held_r1, joint=joint, individual=cases)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("features", type=Path)
    parser.add_argument("scores", type=Path)
    args = parser.parse_args()
    choices = read(HERE / "results/selection.json")
    previous = read(HERE / "results/summary.json")
    with np.load(args.features / "bank.npz") as bank:
        even = bank["even"]
        panels = {tag: load_panel(tag, args.features, args.scores, bank["features"]) for tag in ROWS}
    owner_ids = np.concatenate([panel["ids"] for panel in panels.values()])
    hidden = np.zeros_like(even)
    hidden[owner_ids] = True
    hidden[even] = False
    hidden[owner_ids[:, 0]] = False
    report = {tag: panel_diagnosis(panel, choices[tag], hidden, previous[tag]) for tag, panel in panels.items()}
    report["selection_sha256"] = digest(HERE / "results/selection.json")
    report["scope"] = "Post hoc; fixed same-panel strict-R3 gallery; one replacement per contrast. Effects can interact."
    save(HERE / "results/diagnosis.json", report)


if __name__ == "__main__":
    main()
