"""For each actual switch, measure one replacement in the fixed held-out strict-R3 gallery."""
import argparse
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from select_and_evaluate import gold_mask, mean_recall, read, save


def main():
    parser = argparse.ArgumentParser()
    for key in ("data", "bank", "output"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    choices = read(args.output / "selection.json")
    summary = read(args.output / "summary.json")
    captions = np.array(summary["hidden_caption_ids"])
    rows = read(args.data / "rows.json")
    with np.load(args.data / "panel.npz") as p, np.load(args.bank) as b:
        np.testing.assert_array_equal(p["images"], [d["image"] for d in choices])
        gold = gold_mask(p["caption_ids"], captions)
        sims = p["visual"].astype(float) @ b["features"][captions].astype(float).T
    base = sims[np.arange(len(rows)), [d["strict"] for d in choices]]
    baseline = mean_recall(base, gold)
    gallery = base.copy()
    cases = []
    for i, d in enumerate(choices):
        a, b = d["strict"], d["new"]
        if a == b:
            continue
        gallery[i] = sims[i, b]
        gap = mean_recall(gallery, gold) - baseline
        gallery[i] = base[i]
        s = np.array(read(args.data / "scores" / (d["image"] + ".json"))["text_scores"])
        margins = s[:, ::2] - s[:, 1::2]
        count = (margins[:, 2:] > 0).reshape(8, 2, 2).sum(2)
        cases.append(dict(image=d["image"], attribute=rows[i]["attribute"], strict_slot=a, new_slot=b,
                          heldout_mR_single_swap=gap, DE_FG_strict=count[a].tolist(), DE_FG_new=count[b].tolist(),
                          visible_detail=rows[i]["A"][0], ordinary=rows[i]["captions"][0]))
    save(args.output / "changed_cases.json", cases)


if __name__ == "__main__":
    main()
