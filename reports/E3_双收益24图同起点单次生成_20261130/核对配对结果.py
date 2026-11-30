"""Cross-check per-image paired changes and count previously correct or incorrect detail judgments."""
import argparse
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent
REPORTS = ROOT.parent
RECALL = [f"{direction}_R{k}" for direction in ("I2T", "T2I") for k in (1, 5, 10)]


def read_gzip(path):
    with gzip.open(path, "rt") as stream:
        return [json.loads(line) for line in stream]


def contrast(lhs, rhs, labels):
    delta = np.asarray(lhs, float) - np.asarray(rhs, float)
    groups = list(dict.fromkeys(labels))
    assigned = np.array([groups.index(k) for k in labels])
    group_delta = np.bincount(assigned, weights=delta)
    group_size = np.bincount(assigned)
    draw = np.random.default_rng(20261125).integers(len(groups), size=(20000,len(groups)))
    means = group_delta[draw].sum(axis=1) / group_size[draw].sum(axis=1)
    return dict(delta=float(delta.mean()), ci=np.quantile(means, [.025,.975]).tolist())


def calculate(raw):
    observations = read_gzip(raw)
    arms = {item["arm"] for item in observations}
    assert arms == {"strict","new"}
    assert all(item["seed"] == "a" for item in observations)
    fine_file = REPORTS / "E3_UCM多描述奖励同预算RFPO_20261124/inputs/panel.json"
    full_file = REPORTS / "E3-2_UCM与RSITMD独立复验_20261124/inputs/ucm.json"
    full = json.loads(full_file.read_bytes())
    pixels = {r["rgb_sha256"] for r in full}
    fine = [r for r in json.loads(fine_file.read_bytes()) if r["rgb_sha256"] in pixels]
    assert len(full) == 210 and len(fine) == 106 and len(set(r["pair"] for r in fine)) == 53
    roster = json.loads((ROOT / "inputs/roster.json").read_bytes())["rows"]
    train_attributes = {r["attribute"] for r in roster}
    out = {"observations_sha256":hashlib.sha256(raw.read_bytes()).hexdigest()}
    for tag, rows in (("official",full),("first106",fine)):
        arrays = {}
        for arm in arms:
            subset = [r for r in observations if r["arm"] == arm and r["panel"] == tag]
            by_rgb = {r["rgb"]:r for r in subset}
            assert len(subset) == len(by_rgb) == len(rows)
            values = [by_rgb[r["rgb_sha256"]] for r in rows]
            assert [r["image"] for r in values] == [r["image"] for r in rows]
            keys = RECALL + ["mR"] if tag == "official" else ["D", "E", "DE", "mrr"]
            arrays[arm] = {k:np.array([r["metrics"][k] for r in values]) for k in keys}
            if tag == "official":
                np.testing.assert_allclose(arrays[arm]["mR"], np.mean([arrays[arm][k] for k in RECALL],axis=0),
                                           rtol=0,atol=1e-14)
            else:
                np.testing.assert_array_equal(arrays[arm]["DE"], (arrays[arm]["D"] + arrays[arm]["E"])/2)
        strict, new = arrays["strict"], arrays["new"]
        labels = [r["image"] if tag == "official" else r["pair"] for r in rows]
        out[tag] = {k:{"strict":float(strict[k].mean()), "new":float(new[k].mean()),
                       **contrast(new[k],strict[k],labels)} for k in keys}
        if tag == "first106":
            before = np.stack((strict["D"],strict["E"]),axis=1)
            after = np.stack((new["D"],new["E"]),axis=1)
            assert set(np.unique(np.stack((before, after)))) <= {0.,1.}
            out["detail_changes"] = {f"{i}_to_{j}":int(np.sum((before==i)&(after==j)))
                                     for i in (0,1) for j in (0,1)}
            changes = []
            for i, j in zip(*np.where(before != after)):
                r = rows[i]
                wording = ("D","E")[j]
                changes.append(dict(image=r["image"], pair=r["pair"], wording=wording,
                                    gold_text=r[wording][0], attribute=r["attribute"],
                                    training_attribute=r["attribute"] in train_attributes,
                                    strict=int(before[i,j]), new=int(after[i,j])))
            out["question_changes"] = changes
            covered = np.array([r["attribute"] in train_attributes for r in rows])
            out["attribute_diagnostic"] = {
                key:dict(images=int(mask.sum()), questions=int(2*mask.sum()),
                         strict_correct=int(before[mask].sum()),new_correct=int(after[mask].sum()))
                for key,mask in (("same_attribute_id_as_training",covered),("other_attribute_id",~covered))}
            image_delta = (after-before).sum(axis=1)
            out["detail_images"] = {str(k):v for k,v in sorted(Counter(int(x) for x in image_delta).items())}
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("raw",type=Path)
    p.add_argument("output",type=Path)
    args = p.parse_args()
    r = calculate(args.raw)
    args.output.write_text(json.dumps(r,ensure_ascii=False,indent=2,allow_nan=False)+"\n")
