"""Post-hoc reachability on the two known development panels, with hidden labels."""
import argparse
from pathlib import Path
import sys

import numpy as np

OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT.parent))
from diagnosis import retrieval
from paired import summarize
from select_and_evaluate import digest, gold_mask, load_panel, read, save


def diagnose(panel, choices, frozen):
    n = len(choices)
    images = np.arange(n)
    assert [r["image"] for r in panel["rows"]] == [r["image"] for r in choices]
    assert [r["pair"] for r in panel["rows"]] == [r["pair"] for r in choices]
    strict = np.array([r["strict"] for r in choices])
    actual = np.array([r["new"] for r in choices])
    original = np.array([r["R2"] for r in choices])
    hidden = np.array(frozen["hidden_caption_ids"])
    gold = gold_mask(panel["ids"], hidden)
    assert gold.any(axis=0).all() and gold.any(axis=1).sum() == frozen["valid_i2t"]
    sims = panel["sims"][:, :, hidden]
    base = sims[images, strict]
    baseline = retrieval(base, gold)
    scores = np.asarray([r["text_scores"] for r in panel["scores"]])
    margins = scores[:, :, ::2] - scores[:, :, 1::2]
    assert margins.shape == (n, 8, 6)
    hits = margins > 0
    ab = hits[:, :, :2]
    weakest = margins[:, :, :2].min(axis=2)
    ab_ok = ((ab | ~ab[images, strict][:, None]).all(axis=2)
             & (weakest >= weakest[images, strict][:, None]))
    counts = hits[:, :, 2:].reshape(n, 8, 2, 2).sum(axis=-1)
    details_ok = (counts >= counts[images, strict][:, None]).all(axis=-1)
    allowed = ab_ok & details_ok
    assert allowed[images, strict].all()
    selected = strict.copy()
    gallery = base.copy()
    cases = []
    for i, row in enumerate(choices):
        changes = []
        for slot in range(8):
            gallery[i] = sims[i, slot]
            scores_at_slot = retrieval(gallery, gold)
            changes.append({metric: scores_at_slot[metric] - value for metric, value in baseline.items()})
        gallery[i] = base[i]
        assert max(abs(gap) for gap in changes[strict[i]].values()) == 0
        gain = np.array([d["mR"] for d in changes])
        valid = np.flatnonzero(allowed[i])
        highest = max(gain[valid])
        if highest > 1e-12:
            selected[i] = valid[gain[valid] >= highest - 1e-12][0]
        cases.append({
            "image": row["image"], "pair": row["pair"], "strict": int(strict[i]),
            "first_round_actual": int(actual[i]), "posthoc": int(selected[i]),
            "AB_ok": ab_ok[i].tolist(), "DE_FG_ok": details_ok[i].tolist(),
            "DE_FG_counts_by_slot": counts[i].tolist(), "single_swap_deltas_by_slot": changes,
        })

    sims_by_arm, details_by_arm = {}, {}
    # summarize's "new" entry here represents the post-hoc selection.
    for name, slots in (("R2", original), ("strict", strict), ("new", selected)):
        sims_by_arm[name] = sims[images, slots]
        details_by_arm[name] = counts[images, slots] / 2
    summary = summarize(sims_by_arm, gold, [r["pair"] for r in choices], details_by_arm)
    for metric, record in summary["levels"]["strict"].items():
        np.testing.assert_allclose(record["mean"], frozen["paired"]["levels"]["strict"][metric]["mean"],
                                   atol=1e-12, rtol=0)
    improved = selected != strict
    real_change = actual != strict
    assert np.all(counts[images, selected] >= counts[images, strict])
    return {
        "n_images": n, "n_single_improvable": int(improved.sum()),
        "n_first_round_changed": int(real_change.sum()),
        "n_single_improvable_among_first_round_changed": int((improved & real_change).sum()),
        "n_single_improvable_among_strict_changed_from_R2": int((improved & (strict != original)).sum()),
        "n_first_round_selected_same_as_posthoc_among_improvable_changed":
            int((improved & real_change & (selected == actual)).sum()),
        "n_eligible_alternative_slots": int(allowed.sum()) - n,
        "levels": {"strict": summary["levels"]["strict"], "posthoc": summary["levels"]["new"]},
        "joint_posthoc_minus_strict": summary["contrasts"]["new-strict"],
        "bootstrap": summary["bootstrap"], "images": cases,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("features", type=Path)
    parser.add_argument("scores", type=Path)
    args = parser.parse_args()
    choices_path = OUT.parent / "results/selection.json"
    summary_path = OUT.parent / "results/summary.json"
    choices, frozen = read(choices_path), read(summary_path)
    result = {}
    with np.load(args.features / "bank.npz") as bank:
        features = bank["features"]
        for tag in ("98", "118"):
            panel = load_panel(tag, args.features, args.scores, features)
            result[tag] = diagnose(panel, choices[tag], frozen[tag])
    save(OUT / "results.json", {
        "interpretation": "Post-hoc empirical candidate reachability on the two known development panels. "
                          "The procedure uses evaluation captions and both held-out detail labels for selection. "
                          "Joint results describe this particular assignment. Intervals condition on the selected "
                          "answers and fixed gallery. Neither a deployable selection method nor a global optimum.",
        "units": "0–1", "frozen_selection_sha256": digest(choices_path),
        "frozen_summary_sha256": digest(summary_path), "panels": result,
    })


if __name__ == "__main__":
    main()
