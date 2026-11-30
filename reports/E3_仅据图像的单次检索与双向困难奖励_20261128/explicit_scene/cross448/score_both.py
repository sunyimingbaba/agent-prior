"""Evaluate the two registered UCM operators on the same verified four-policy RSITMD gallery."""
from collections import Counter, defaultdict
from pathlib import Path
import hashlib
import ast
from math import comb
import json
import re
import sys
import zipfile

import numpy as np

HERE = Path(__file__).resolve().parent
STAGE = HERE.parents[1]
SOURCE = STAGE / "selective_scene/cross448"
sys.path.insert(0, str(HERE.parent))
from evaluate_explicit import conflict_mask, mapped_labels
from calibrate_explicit import ExplicitNames, SELECTIVE, load, read, save, sha
from score import classify, conflicts, context, ordered
from image_inputs import CUP, FORM
from image_metrics import cross, metric


def score_gallery(matrix, pos, classes):
    paired = matrix[:, pos.ravel()]
    within = np.full((len(pos), 2), np.nan)
    hits = np.empty((len(pos), 6))
    rr = np.full(len(pos), np.nan)
    for i, ids in enumerate(pos):
        slots = np.arange(5*i, 5*i+5)
        hits[i, :3] = cross.hits(paired[i], slots)
        hits[i, 3:] = np.mean([cross.hits(paired[:, j], [i]) for j in slots], axis=0)
        alternatives = set(ids) - {ids[0]}
        if alternatives:
            other = np.delete(matrix[i], np.unique(ids))
            reciprocals = []
            for target in alternatives:
                first = 1 + np.sum(other > matrix[i, target])
                ties = np.sum(other == matrix[i, target])
                reciprocals.append(np.mean(1 / np.arange(first, first+ties+1)))
            rr[i] = np.mean(reciprocals)
        members = np.flatnonzero(classes == classes[i])
        if len(members) >= 2:
            cls_slots = (5 * members[:, None] + np.arange(5)).ravel()
            identity = int(np.flatnonzero(members == i)[0])
            local_slots = 5 * identity + np.arange(5)
            within[i, 0] = cross.hits(paired[i, cls_slots], local_slots)[0]
            within[i, 1] = np.mean([cross.hits(paired[members, j], [identity])[0] for j in slots])
    fields = ["I2T_R1", "I2T_R5", "I2T_R10", "T2I_R1", "T2I_R5", "T2I_R10"]
    return {**dict(zip(fields, hits.T, strict=True)), "mR":hits.mean(1), "mrr":rr,
            "R1_within":within.mean(1), "R1_within_I2T":within[:,0], "R1_within_T2I":within[:,1]}


def prior_scorer():
    path = STAGE.parent / "E3_视觉细节复核与RFPO_20261127/cross448/code/score.py"
    manifest = read(SOURCE / "inputs/manifest.json")
    assert sha(path) == manifest["external"]["old448_score"]
    tree = ast.parse(path.read_text())
    wanted = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in ("independent", "tie_hits")]
    assert len(wanted) == 2
    namespace = {"np":np, "comb":comb}
    exec(compile(ast.Module(body=wanted, type_ignores=[]), str(path), "exec"), namespace)
    return namespace["independent"]


def two_key_mr(raw, down, pos):
    slots = pos.ravel()
    raw, down = raw[:, slots], down[:, slots]

    def recall(values, blocked, positive):
        best_band = np.min(blocked[positive])
        allowed = positive[blocked[positive] == best_band]
        best = values[allowed].max()
        higher = np.count_nonzero((blocked < best_band) | ((blocked == best_band) & (values > best)))
        tied = np.count_nonzero((blocked == best_band) & (values == best))
        wins = np.count_nonzero(values[allowed] == best)
        total = 0.
        for rank in (1, 5, 10):
            left = rank - higher
            if left > 0:
                total += 1 if left > tied - wins else 1 - comb(tied - wins, left) / comb(tied, left)
        return total / 3

    mr = []
    for i in range(len(pos)):
        positive = np.arange(5*i, 5*i+5)
        forward = recall(raw[i], down[i], positive)
        backward = np.mean([recall(raw[:,j], down[:,j], np.array([i])) for j in positive])
        mr.append((forward + backward) / 2)
    return np.array(mr)

def measure_conditions(method, masks, vectors, bank, pos, scenes, names, receipt, class_metadata):
    data, counts = {}, {}
    old = prior_scorer()
    for condition, mask in masks.items():
        counts[condition] = dict(comparisons=len(pos)*pos.size, demoted=int(mask[:,pos.ravel()].sum()),
                                 positive=pos.size, demoted_positive=int(mask[np.arange(len(pos))[:,None],pos].sum()))
        for tag, visual in vectors.items():
            mat = visual.double().numpy() @ bank["native"].double().numpy().T
            scores = ordered(mat, mask)
            values = score_gallery(scores, pos, scenes)
            if "_strict_" in tag:
                np.testing.assert_allclose(values["mR"], two_key_mr(mat, mask, pos), atol=1e-13, rtol=0)
            if condition == "none":
                _, raw, per_image = old(visual, bank, "native")
                assert np.all(per_image == 5)
                np.testing.assert_allclose(values["mR"], (raw / [1,1,1,5,5,5]).mean(1), rtol=0, atol=1e-13)
            data[tag.removesuffix("none")+condition] = values
    stats = {}
    def record(a, b):
        dst = {}
        for k in data["a_"+a]:
            series = np.stack([data[s+"_"+a][k] - (data[s+"_"+b][k] if b else 0) for s in "ab"])
            dst[k] = metric(series, names, False)
        stats[a+"-"+b if b else a] = dst
    for arm in ("r2","strict"):
        for c in masks:
            record(arm+"_"+c, None)
        for c in ("none","shuffled"):
            record(arm+"_real", arm+"_"+c)
    for c in masks:
        record("strict_"+c, "r2_"+c)
    checks = {f"mR_real_minus_{c}_lower":stats["strict_real-strict_"+c]["mR"]["interval"][0] > 0
              for c in ("none", "shuffled")}
    if method == "explicit_scene":
        checks["within_real_minus_none"] = stats["strict_real-strict_none"]["R1_within"]["mean"] >= 0
    return dict(status="complete", method=method, images=len(pos), captions=pos.size, unique_captions=bank["native"].shape[0],
                source=receipt, gate=sha(SOURCE / "inputs/gate.json"), code=sha(Path(__file__)),
                class_metadata=class_metadata, independent_mR_for_each_strict_condition=True,
                summaries=stats, trigger_counts=counts, criteria=checks,
                cross_domain_replication=all(checks.values()))


def main(incoming):
    lock = read(SOURCE / "inputs/manifest.json")
    gate = read(SOURCE / "inputs/gate.json")
    assert gate["branch"] == "first_round" and gate["lock"] == sha(SOURCE / "inputs/manifest.json")
    assert all(sha(SOURCE / f) == h for f, h in lock["files"].items())
    receipt = read(incoming / "remote_receipt.json")
    proofs = read(incoming / "verified.json")
    assert receipt["verified"] == sha(incoming / "verified.json") and receipt["gate"] == sha(SOURCE / "inputs/gate.json")
    assert receipt["script"] == sha(HERE / "verify_outputs.py") and proofs["gate"] == receipt["gate"]
    gallery = FORM / "inputs/rsitmd.json"
    features = FORM / "results/rsitmd_text.pt"
    assert sha(gallery)==lock["prior_gallery"] and sha(features)==lock["external"]["gallery_text"]
    originals = read(gallery)
    rows = read(SOURCE / "inputs/roster.json")
    names = [r["image"] for r in rows]
    assert [r["image"] for r in originals] == names and all(r["size"] == [256,256] for r in originals)
    assert [r["rgb_sha256"] for r in originals] == [r["rgb"] for r in rows]
    assert all(r["feedback"] == proofs["items"][r["rgb"]]["feedback"] for r in rows)
    with zipfile.ZipFile(CUP / "datasets/RSITMD_original.zip") as z:
        raw = z.read("dataset_RSITMD.json")
    annotation = {r["filename"]:r for r in json.loads(raw)["images"]}
    assert all([s["raw"] for s in annotation[r["image"]]["sentences"]] == r["captions"] for r in originals)
    scenes = np.array([re.fullmatch(r"(.+)_\d+\.tif", name).group(1) for name in names])
    class_metadata = dict(source="Original RSITMD filename prefix before numeric suffix. Targets with >=2 images enter within-scene R@1.",
                          annotation_sha256=hashlib.sha256(raw).hexdigest(), sizes=dict(Counter(scenes.tolist())),
                          within_images=sum(n for n in Counter(scenes).values() if n>1))
    ids = [r["rgb"] for r in rows]
    donor = read(SOURCE / "inputs/donors.json")
    assert set(ids)==set(donor)==set(donor.values())
    feedback = {r["rgb"]:r["feedback"] for r in rows}
    bank = load(features)
    pos = bank["caption_order"].numpy().reshape(448, 5)
    literal = read(HERE.parent / "校准决定.json")
    assert sha(HERE.parent / "校准决定.json") == gate["explicit_calibration"] and literal["validation"]["passed"]
    assert sha(HERE.parent / "calibrate_explicit.py") == literal["implementation"]
    labels = literal["classes"]
    text_labels = mapped_labels(len(bank["native"]), ((idx, row["captions"]) for idx,row in zip(pos, originals, strict=True)),
                                ExplicitNames(labels), literal["retained"])
    model, calibration, prior_classes = context()
    assert prior_classes == labels and gate["thresholds"] == sha(SELECTIVE / "校准锁定.json")
    tp, tc = classify(bank["native"], model)
    masks = defaultdict(dict)
    for c in ("none","real","shuffled"):
        evidence = [feedback[donor[k] if c=="shuffled" else k] for k in ids]
        im = [s.split(", ")[0].rsplit(" (",1) for s in evidence]
        imp = np.array([labels.index(a) for a,b in im])
        ic = np.array([float(b[:-1]) for a,b in im])
        for method, mask in (("explicit_scene",conflict_mask(evidence, labels, literal["supported_images"], literal["image_cutoff"], text_labels)),
                             ("selective_scene",conflicts(tp,tc,imp,ic,model,calibration))):
            if c=="none":
                mask.fill(False)
            masks[method][c]=mask
    vectors = {}
    for tag in gate["tags"]:
        path = incoming / tag / "features.pt"
        p = receipt["groups"][tag]
        assert p["count"] == 448 and p["features"] == sha(path) and p["adapter"]==gate["policies"][tag]["adapter"]
        obj = load(path)
        assert obj["images"]==names and obj["features"].shape==(448,768)
        vectors[tag] = obj["features"]
    for method, masks_by_condition in masks.items():
        outcome = measure_conditions(method, masks_by_condition, vectors, bank, pos, scenes, names, sha(incoming/"remote_receipt.json"), class_metadata)
        if method == "explicit_scene":
            outcome["caption_slots_with_eligible_name"] = int((text_labels[pos]>=0).sum())
        dest = STAGE / method / "cross448/results"
        dest.mkdir(exist_ok=True)
        save(dest / "跨库筛查20261130.json", outcome)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
