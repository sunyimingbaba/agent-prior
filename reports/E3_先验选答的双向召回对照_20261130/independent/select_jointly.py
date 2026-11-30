"""One pass over the visible training gallery, followed by frozen held-out scoring."""
import argparse
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from evaluate import evaluate
from select_and_evaluate import ROWS, digest, gold_mask, heldout, read, save, strict_and_admissible

TOL = 1e-12


def visible_scores(gallery, gold):
    values = {k: float(v.mean()) for k, v in evaluate(gallery, gold).items()}
    return np.array([np.mean(list(values.values())), values["I2T_R1"], values["T2I_R1"]])


def choose(panel, even, hidden):
    owners = panel["ids"]
    captions = np.unique(owners)
    captions = captions[~hidden[captions]]
    gold = gold_mask(owners, captions)
    assert gold.any(1).all() and gold.any(0).all()
    decisions = []
    for i, (row, score) in enumerate(zip(panel["rows"], panel["scores"])):
        base, strict, allowed = strict_and_admissible(row, score, panel["sims"][i], even, hidden)
        ab = np.array(score["text_scores"])[:, :4]
        margins = ab[:, ::2] - ab[:, 1::2]
        allowed = [int(j) for j in allowed if np.all(margins[j] >= margins[strict])]
        assert strict in allowed
        decisions.append(dict(image=row["image"], pair=row["pair"], R2=base, strict=strict, new=strict,
                              allowed=allowed, visible_mR_gain=0.0))
    ix = np.arange(len(owners))
    strict_slots = [d["strict"] for d in decisions]
    gallery = np.ascontiguousarray(panel["sims"][ix, strict_slots][:, captions])
    before = visible_scores(gallery, gold)
    current = before.copy()
    for i in sorted(ix, key=lambda j: panel["rows"][j]["rgb_sha256"]):
        d = decisions[i]
        if len(d["allowed"]) == 1:
            continue
        best = current.copy()
        for slot in d["allowed"]:
            gallery[i] = panel["sims"][i, slot, captions]
            values = visible_scores(gallery, gold)
            if np.all(values[1:] >= current[1:] - TOL) and values[0] > best[0] + TOL:
                d["new"] = slot
                best = values
        gallery[i] = panel["sims"][i, d["new"], captions]
        d["visible_mR_gain"] = float(best[0] - current[0])
        current = best
    after = visible_scores(gallery, gold)
    np.testing.assert_allclose(current, after, rtol=0, atol=TOL)
    assert np.all(after >= before - TOL)
    np.testing.assert_allclose(sum(d["visible_mR_gain"] for d in decisions), after[0]-before[0],
                               atol=TOL, rtol=0)
    return decisions, dict(text_queries=len(captions), metrics=["mR", "I2T_R1", "T2I_R1"],
                           before=before.tolist(), after=after.tolist())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    parser.add_argument("bank", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--cohort", type=Path, default=HERE / "cohort.json")
    args = parser.parse_args()
    rows = read(args.data / "rows.json")
    lock = read(args.data / "manifest.json")
    cohort = read(args.cohort)
    assert lock["cohort_sha256"] == digest(args.cohort)
    assert [(r["image"], r["rgb_sha256"]) for r in rows] == [
        (r["image"], r["rgb_sha256"]) for r in cohort["rows"]]
    with np.load(args.bank) as bank, np.load(args.data / "panel.npz") as v:
        even = bank["even"]
        assert lock["files"]["panel.npz"] == digest(args.data / "panel.npz")
        assert lock["files"]["rows.json"] == digest(args.data / "rows.json")
        np.testing.assert_array_equal(v["images"], [r["image"] for r in rows])
        np.testing.assert_array_equal(v["rgb"], [r["rgb_sha256"] for r in rows])
        ids = v["caption_ids"]
        np.testing.assert_array_equal(ids, [r["native_ids"] for r in rows])
        np.testing.assert_array_equal(v["text"], bank["features"][ids])
        sims = v["visual"].astype(np.float64) @ bank["features"].astype(np.float64).T
    old = [r for path in ROWS.values() for r in read(path)]
    assert {r["rgb_sha256"] for r in rows}.isdisjoint(r["rgb_sha256"] for r in old)
    pairs, counts = np.unique([r["pair"] for r in rows], return_counts=True)
    assert np.all(counts == 2)
    assert all({r["side"] for r in rows if r["pair"] == pair} == {0, 1} for pair in pairs)
    hidden = np.zeros_like(even)
    hidden[ids] = True
    hidden[even] = False
    hidden[[r["native_ids"][0] for r in old + rows]] = False
    scores = []
    for r in rows:
        path = args.data / "scores" / (r["image"] + ".json")
        assert digest(path) == lock["files"]["scores/" + path.name]
        data = read(path)
        assert (data["image"], data["rgb"], data["pair"], data["side"]) == (
            r["image"], r["rgb_sha256"], r["pair"], r["side"])
        scores.append(data)
    panel = dict(rows=rows, ids=ids, sims=sims, scores=scores)
    decisions, visible = choose(panel, even, hidden)
    args.output.mkdir(parents=True, exist_ok=True)
    save(args.output / "selection.json", decisions)
    result = heldout(panel, decisions, hidden)
    result["visible"] = visible
    result["selection_sha256"] = digest(args.output / "selection.json")
    result["manifest_sha256"] = digest(args.data / "manifest.json")
    save(args.output / "summary.json", result)


if __name__ == "__main__":
    main()
