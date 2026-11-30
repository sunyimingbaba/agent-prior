"""Freeze every eligible natural pair left after the first independent panel."""
import json
import runpy
from collections import defaultdict
from pathlib import Path


HERE = Path(__file__).resolve().parent
FIRST = HERE.parent / "independent"
FIRST_SHA = "4e48cc7708a7e7733f9a13d3be6e6f952ec2301505a53946fa1279dc0898421a"
source = runpy.run_path(str(FIRST / "manifest.py"))
read, sha = source["read"], source["sha"]


def build():
    previous = FIRST / "cohort.json"
    assert sha(previous) == FIRST_SHA
    first = read(previous)
    assert source["build"]() == first  # Recheck the original 270 RGBs, wording, vectors and file hashes.
    inputs = source["POOL"] / "scoring/inputs"
    labels = read(source["CAL"] / "collection/inputs/catalog.json")["pool270"]
    groups = defaultdict(list)
    for row in read(inputs / "rows.json"):
        groups[row["pair"]].append(row)
    exclusions = {}
    for name, (path, _) in source["PANELS"].items():
        data = read(path)
        rows = data["rows"] if isinstance(data, dict) else data
        exclusions[name] = {r["rgb_sha256"] for r in rows}
    first_hashes = {r["rgb_sha256"] for r in first["rows"]}
    first_pairs = {r["pair"] for r in first["rows"]}
    old_hashes = set.union(*exclusions.values())
    by_attr = defaultdict(list)
    for group in groups.values():
        a, b = sorted(group, key=lambda r: r["side"])
        key = tuple(sorted((a["rgb_sha256"], b["rgb_sha256"])))
        if a["attribute"] in first["attribute_counts"] and not old_hashes.intersection(key):
            by_attr[a["attribute"]].append((key, (a, b)))
    counts = {}
    selected = []
    for attr, earlier in first["attribute_counts"].items():
        eligible = sorted(by_attr[attr], key=lambda p: p[0])
        assert len(eligible) == earlier["eligible_pairs"]
        keep = [pair for key, pair in eligible if pair[0]["pair"] not in first_pairs]
        assert len(keep) + earlier["selected_pairs"] == len(eligible)
        counts[attr] = dict(eligible_pairs=len(eligible), first_panel_pairs=earlier["selected_pairs"],
                            selected_pairs=len(keep))
        for pair in keep:
            for row in pair:
                assert row["rgb_sha256"] not in first_hashes and row["split"] == "train"
                texts = labels[row["image"]]["texts"]
                selected.append(dict(row, F=texts["F"], G=texts["G"]))
    hashes = {r["rgb_sha256"] for r in selected}
    all_eligible = {r["pair"] for group in by_attr.values() for _, pair in group for r in pair}
    selected_pairs = {r["pair"] for r in selected}
    assert selected_pairs.isdisjoint(first_pairs) and selected_pairs | first_pairs == all_eligible
    assert (len(all_eligible), len(first_pairs), len(selected_pairs), len(hashes), len(selected)) == (88, 55, 33, 66, 66)
    overlaps = {name: len(hashes & ids) for name, ids in exclusions.items()}
    overlaps["independent110"] = len(hashes & first_hashes)
    assert not any(overlaps.values())
    return dict(first, selection="All whole eligible pairs outside the frozen 110-image panel, in attribute and RGB-pair order.",
                selected_images=len(selected), selected_pairs=len(selected_pairs), attribute_counts=counts,
                selected_rgb_intersections=overlaps, exclusion_panel_images=dict(first["exclusion_panel_images"], independent110=110),
                first_cohort_sha256=FIRST_SHA, first_manifest_sha256=first["manifest_py_sha256"],
                manifest_py_sha256=sha(Path(__file__)), rows=selected)


if __name__ == "__main__":
    output = HERE / "cohort.json"
    encoded = (json.dumps(build(), ensure_ascii=False, allow_nan=False, indent=2) + "\n").encode()
    if output.exists():
        assert output.read_bytes() == encoded
    else:
        with output.open("xb") as file:
            file.write(encoded)
    print(output.name, sha(output))
