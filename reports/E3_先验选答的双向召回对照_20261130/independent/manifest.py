"""Freeze a pair-disjoint UCM candidate panel before sampling any answers."""
import hashlib
import io
import json
from collections import defaultdict
from pathlib import Path

import pyarrow as pa
import pyarrow.ipc as ipc
import torch
from PIL import Image


HERE = Path(__file__).resolve().parent
REPORTS = HERE.parents[1]
POOL = REPORTS / "E3_回填后双收益训练图筛选_20261127"
DPO = REPORTS / "E3_双收益回答对的偏好训练_20261127"
CAL = REPORTS / "E3_困难奖励跨图跨措辞校准_20261127"
VISUAL = REPORTS / "E3_视觉细节复核与RFPO_20261127"
EARLIER = REPORTS / "E3_固定问题自然八答的困难奖励验证_20261130"
PRIOR = REPORTS / "E3_仅据图像的单次检索与双向困难奖励_20261128"
TABLE = Path.home() / "cup-deploy-assets/arrow/ucm/ucm_caption_karpathy_label_train.arrow"
PANELS = {
    "development98": (DPO / "validation98/fresh98/inputs/rows.json", 98),
    "followup118": (CAL / "followup_pool/inputs/rows.json", 118),
    "first_round24": (PRIOR / "first_round/inputs/roster.json", 24),
    "dpo24": (DPO / "inputs/train_pairs.json", 24),
    "training_signal24": (VISUAL / "training_signal/third/inputs/roster.json", 24),
    "official210": (REPORTS / "E3-2_UCM与RSITMD独立复验_20261124/inputs/ucm.json", 210),
    "extended164": (VISUAL / "extra164/inputs/rows.json", 164),
    "detail126": (REPORTS / "E3_UCM多描述奖励同预算RFPO_20261124/inputs/panel.json", 126),
}


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def build():
    inputs = POOL / "scoring/inputs"
    rows_file = inputs / "rows.json"
    vectors_file = inputs / "vectors.pt"
    labels_file = CAL / "collection/inputs/catalog.json"
    feedback_file = POOL / "sampling/feedback_verified.json"
    proof = read(inputs / "manifest.json")
    assert proof["compiled"] == {p.name: sha(p) for p in (rows_file, vectors_file)}
    rows = read(rows_file)
    labels = read(labels_file)["pool270"]
    feedback = read(feedback_file)["images"]
    vectors = torch.load(vectors_file, map_location="cpu", weights_only=True)
    assert len(rows) == len({r["rgb_sha256"] for r in rows}) == len(labels) == 270
    panels = {}
    exclusions = {}
    for tag, (file, size) in PANELS.items():
        data = read(file)
        panels[tag] = data["rows"] if isinstance(data, dict) else data
        exclusions[tag] = {r["rgb_sha256"] for r in panels[tag]}
        assert len(panels[tag]) == len(exclusions[tag]) == size
    banned = set.union(*exclusions.values())
    shared = set.intersection(*({r["attribute"] for r in panels[tag]}
                                for tag in ("development98", "followup118")))
    canonical = {(r["attribute"], r["side"]): r for r in panels["development98"]}
    assert len(shared) == 22
    by_pair = defaultdict(list)
    for row in rows:
        by_pair[row["pair"]].append(row)
    candidates = defaultdict(list)
    unblocked = 0
    with pa.memory_map(str(TABLE)) as mapping:
        table = ipc.open_file(mapping).read_all()
        for group in by_pair.values():
            a, b = sorted(group, key=lambda r: r["side"])
            assert (a["side"], b["side"]) == (0, 1) and a["attribute"] == b["attribute"]
            for r in (a, b):
                image = r["image"]
                assert r["split"] == "train" and table["path"][r["row"]].as_py() == image
                assert table["caption"][r["row"]].as_py() == r["captions"]
                pixels = Image.open(io.BytesIO(table["image"][r["row"]].as_py())).convert("RGB")
                assert hashlib.sha256(pixels.tobytes()).hexdigest() == r["rgb_sha256"]
                assert (feedback[image]["rgb"], feedback[image]["feedback"]) == (r["rgb_sha256"], r["feedback"])
                meta = labels[image]
                assert (meta["rgb"], meta["pair"], meta["side"]) == (r["rgb_sha256"], r["pair"], r["side"])
                assert vectors[image].shape == (12, 768)
                assert all(r[k] == meta["texts"][k] for k in "ABDE")
            left, right = labels[a["image"]]["texts"], labels[b["image"]]["texts"]
            assert all(left[k] == right[k][::-1] for k in "ABDEFG")
            u, v = vectors[a["image"]], vectors[b["image"]]
            assert torch.equal(u[::2], v[1::2]) and torch.equal(u[1::2], v[::2])
            key = tuple(sorted((a["rgb_sha256"], b["rgb_sha256"])))
            if banned.intersection(key):
                continue
            unblocked += 1
            if a["attribute"] in shared:
                for r in (a, b):
                    assert all(r[k] == canonical[r["attribute"], r["side"]][k] for k in "ABDE")
                candidates[a["attribute"]].append((key, (a, b)))
    counts = {}
    selected = []
    for attr in sorted(shared):
        eligible = sorted(candidates[attr], key=lambda item: item[0])
        chosen = eligible[:3]
        counts[attr] = {"eligible_pairs": len(eligible), "selected_pairs": len(chosen)}
        for _, pair in chosen:
            for r in pair:
                assert len(r["alt_ids"]) >= 2
                texts = labels[r["image"]]["texts"]
                selected.append(dict(r, F=texts["F"], G=texts["G"]))
    selected_rgb = {r["rgb_sha256"] for r in selected}
    assert len(selected_rgb) == len(selected)
    overlaps = {k: len(ids & selected_rgb) for k, ids in exclusions.items()}
    assert not any(overlaps.values())
    protocol = read(EARLIER / "lock.json")
    sources = [rows_file, vectors_file, inputs / "manifest.json", labels_file, feedback_file,
               EARLIER / "lock.json", *(file for file, _ in PANELS.values())]
    return {
        "question": protocol["query"],
        "generation": {"adapter_sha256": protocol["adapter"], "template_sha256": protocol["template"],
                       "sampler_sha256": protocol["sampler"], "cold_start": "R0 A", "candidates_per_image": 8,
                       "seed_rule": "301130000 + 1000 * row", "first_round": "image_and_fixed_question",
                       "max_rounds": 3, "max_new_tokens_per_round": 64},
        "selection": "Keep whole pairs with zero excluded RGB hashes and an attribute present in both 98 and 118. Sort pairs by their two lexicographically sorted RGB SHA256 hashes, take the first three per attribute, and order rows by side.",
        "pool_images": len(rows), "pool_pairs": len(by_pair), "pairs_after_rgb_exclusion": unblocked,
        "eligible_shared_attribute_pairs": sum(x["eligible_pairs"] for x in counts.values()),
        "selected_pairs": len(selected) // 2, "selected_images": len(selected),
        "attribute_counts": counts, "selected_rgb_intersections": overlaps,
        "exclusion_panel_images": {k: len(v) for k, v in exclusions.items()},
        "historical_use": "UCM train images used in earlier caption-conditioned research. The fixed-question samples are a new draw on images disjoint from the listed panels.",
        "sources_sha256_relative_to_reports": {str(p.relative_to(REPORTS)): sha(p) for p in sources},
        "train_arrow": {"file": TABLE.name, "sha256": sha(TABLE)}, "manifest_py_sha256": sha(Path(__file__)),
        "rows": selected,
    }


if __name__ == "__main__":
    path = HERE / "cohort.json"
    expected = (json.dumps(build(), ensure_ascii=False, allow_nan=False, indent=2) + "\n").encode()
    if path.exists():
        assert path.read_bytes() == expected, "Existing cohort does not match the checked sources"
    else:
        with path.open("xb") as dest:
            dest.write(expected)
    print(path.name, sha(path))
