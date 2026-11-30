"""Development follow-up: require retrieval gains on disjoint visible caption sets."""
import argparse
import hashlib
from pathlib import Path

import numpy as np

from evaluate import evaluate
from select_and_evaluate import ROWS, gold_mask, heldout, load_panel, save, strict_and_admissible

TOL = 1e-12


def objectives(sims, gold):
    values = {key: float(x.mean()) for key, x in evaluate(sims, gold).items()}
    return np.array([np.mean(list(values.values())), values["I2T_R1"], values["T2I_R1"]])


def robust_choose(panel, reference, even, hidden, fold):
    decisions = []
    for i, (row, score) in enumerate(zip(panel["rows"], panel["scores"])):
        sims = panel["sims"][i]
        r2, strict, allowed = strict_and_admissible(row, score, sims, even, hidden)
        ids = panel["ids"][i]
        visible = ids[~hidden[ids]]
        final = strict
        best_half = best_full = 0.
        if len(allowed) > 1 and len(np.unique(fold[visible])) == 2:
            owners = np.concatenate([reference["ids"], ids[None]])
            all_ids = np.unique(owners)
            all_ids = all_ids[~hidden[all_ids]]
            objectives_by_set = []
            for captions in (all_ids, all_ids[~fold[all_ids]], all_ids[fold[all_ids]]):
                mask = gold_mask(owners, captions)
                gallery = np.concatenate([reference["sims"][:, 0, :][:, captions], sims[strict:strict+1, captions]])
                baseline = objectives(gallery, mask)
                delta = {}
                for slot in allowed:
                    gallery[-1] = sims[slot, captions]
                    delta[int(slot)] = objectives(gallery, mask) - baseline
                objectives_by_set.append(delta)
            full, first, second = objectives_by_set
            for slot in allowed:
                slot = int(slot)
                half = min(first[slot][0], second[slot][0])
                total = full[slot][0]
                rank1 = min(*first[slot][1:], *second[slot][1:])
                if half <= TOL or total <= TOL or rank1 < -TOL:
                    continue
                if half > best_half + TOL or (abs(half-best_half) <= TOL and total > best_full + TOL):
                    final, best_half, best_full = slot, half, total
        decisions.append(dict(image=row["image"], pair=row["pair"], R2=r2, strict=strict, new=final,
                              min_half_mR_gain=float(best_half), visible_mR_gain=float(best_full)))
    return decisions


def main():
    parser = argparse.ArgumentParser()
    for key in ("features", "scores", "output"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with np.load(args.features / "bank.npz") as bank:
        even = bank["even"]
        panels = {tag: load_panel(tag, args.features, args.scores, bank["features"]) for tag in ROWS}
    ids = np.concatenate([p["ids"] for p in panels.values()])
    hidden = np.zeros_like(even)
    hidden[ids] = True
    hidden[even] = False
    hidden[ids[:, 0]] = False
    fold = np.array([bool(hashlib.sha256(f"e3-visible-recall-half-v1:{i}".encode()).digest()[-1] % 2)
                     for i in range(len(even))])
    choices = {tag: robust_choose(panels[tag], panels[other], even, hidden, fold)
               for tag, other in (("98", "118"), ("118", "98"))}
    save(args.output / "selection.json", choices)
    save(args.output / "summary.json", {tag: heldout(panels[tag], choices[tag], hidden) for tag in panels})


if __name__ == "__main__":
    main()
