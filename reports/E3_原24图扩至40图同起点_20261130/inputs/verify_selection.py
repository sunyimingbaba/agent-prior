"""Verify the fixed 40-image selection against the original native-gallery inputs."""
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPORTS = HERE.parents[1]
OLD = REPORTS / "E3_双收益24图同起点单次生成_20261130/inputs"
SELECT = REPORTS / "E3_原24图单步细节保护_20261130/扩充可行性/拟议清单.json"


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    manifest = read(HERE/"manifest.json")
    assert sha(OLD/"manifest.json") == manifest["parent_manifest"]
    assert sha(SELECT) == manifest["approved_selection"]
    assert sha(OLD/"roster.json") == manifest["parent_roster"]
    for name, digest in manifest["files"].items():
        assert sha(HERE/name) == digest
    for name in ("rows.json", "gallery.npz"):
        assert sha(HERE/name) == sha(OLD/name)
    bank = {r["image"]: r for r in read(HERE/"rows.json")}
    assert len(bank) == 216
    roster = read(HERE/"roster.json")["rows"]
    selected = read(SELECT)["rosters"]["proposed"]["selected_images"]
    assert roster == [bank[r["image"]] for r in selected]
    assert [r for r, s in zip(roster, selected) if s["original"]] == read(OLD/"roster.json")["rows"]
    rgb = [r["rgb_sha256"] for r in roster]
    assert sorted(rgb) == rgb == [r["rgb"] for r in selected]
    assert len(roster) == len(set(rgb)) == 40
    groups = {r["pair"] for r in roster}
    assert len(groups) == 20 and len({r["attribute"] for r in roster}) == 16
    for pair in groups:
        assert sorted(r["side"] for r in roster if r["pair"]==pair) == [0, 1]
    assert all(r["split"] == "train" for r in roster)
    assert all(v["rgb_overlap_all_216"] == 0 for v in manifest["exclusions"].values())
    assert not any(read(SELECT)["heldout_pixel_overlaps"].values())


if __name__ == "__main__":
    main()
