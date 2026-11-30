"""Bind the original frozen image-only generator and scorer to the locked remaining panel."""
import argparse
import importlib.util
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BASE = ROOT.parents[1]
ORIGINAL = BASE / "image_only_candidates_20261130"
POOL = BASE / "aftertool_joint_pool_20261127"
SOURCE = ROOT / "source"
TAG = "66"
sys.path.insert(0, str(ORIGINAL / "code"))
import layout

read, save, sha = layout.read, layout.save, layout.sha
original_locked = layout.locked
old_lock_file = ORIGINAL / "lock.json"


def verify_sources():
    assert sha(old_lock_file) == "2027fc3e91e9605b9cb4883a51f8f1aa37e70e51a997d9ce83f8d1874000cfa1"
    assert sha(ROOT / "cohort.json") == "fdefd9266fe6d8f8347ba2970870c29d01fbc7891dc7c14c3a5f5b2259d576a8"
    assert sha(POOL / "scoring/inputs/manifest.json") == "0ba06fa0dff1501d8e4e827ec0323a2893f64ca9793f8c9789db80e9ab527f11"
    assert sha(POOL / "sampling/feedback_verified.json") == "ac458fb7b2d3f33e26674d7639a5741e559e4f332e877e767aca6aaaa2c167c8"
    lock = original_locked()
    assert sha(POOL / "scoring/code/pool_reader.py") == lock["reader"]
    return lock


def seal():
    lock = verify_sources()
    manifest = read(POOL / "scoring/inputs/manifest.json")
    for name, expected in manifest["compiled"].items():
        assert sha(POOL / "scoring/inputs" / name) == expected
    rows = read(ROOT / "cohort.json")["rows"]
    pool = {r["image"]: r for r in read(POOL / "scoring/inputs/rows.json")}
    feedback = read(POOL / "sampling/feedback_verified.json")["images"]
    assert len(rows) == len({r["rgb_sha256"] for r in rows}) == int(TAG)
    for r in rows:
        src = pool[r["image"]]
        assert all(src[k] == r[k] for k in src)
        assert (feedback[r["image"]]["rgb"], feedback[r["image"]]["feedback"]) == (r["rgb_sha256"], r["feedback"])
        assert len(r["F"]) == len(r["G"]) == 2
    inputs = SOURCE / "inputs"
    inputs.mkdir(exist_ok=True, parents=True)
    for link,target in [(SOURCE / "feedback_verified.json", POOL / "sampling/feedback_verified.json"),
                        (inputs / "vectors.pt", POOL / "scoring/inputs/vectors.pt"),
                        (ROOT / "code", ORIGINAL / "code")]:
        if not link.exists():
            link.symlink_to(target)
        assert link.resolve() == target
    save(inputs / "rows.json", rows)
    manifest["compiled"]["rows.json"] = sha(inputs / "rows.json")
    manifest.update(rows=len(rows), alt_images=len(rows), fg_images=len(rows))
    save(inputs / "manifest.json", manifest)
    lock.update(cohort=sha(ROOT / "cohort.json"), original_lock=sha(old_lock_file),
                original_manifest=sha(POOL / "scoring/inputs/manifest.json"),
                feature_extractor=sha(ROOT.parent / "features/extract.py"),
                launcher=sha(Path(__file__)), queue=sha(ROOT / "blind_queue.sh"),
                third_sources={k:sha(SOURCE / k) for k in ("inputs/vectors.pt", "inputs/manifest.json",
                                                          "inputs/rows.json", "feedback_verified.json")})
    if (ROOT / "lock.json").exists():
        assert read(ROOT / "lock.json") == lock
    else:
        save(ROOT / "lock.json", lock)


def bound_lock():
    lock = read(ROOT / "lock.json")
    assert sha(Path(__file__)) == lock["launcher"]
    assert sha(ROOT / "blind_queue.sh") == lock["queue"]
    assert sha(old_lock_file) == lock["original_lock"]
    assert sha(ROOT / "cohort.json") == lock["cohort"]
    for name, expected in lock["third_sources"].items():
        assert sha(SOURCE / name) == expected
    return lock


def run(stage):
    if stage == "seal":
        seal()
        return
    verify_sources()
    lock = bound_lock()
    layout.ROOT = ROOT
    layout.SOURCES = {TAG: SOURCE}
    layout.locked = bound_lock
    if stage == "sample":
        import sample
        sample.main()
    elif stage == "score":
        import score
        score.main()
    else:
        path = ROOT.parent / "features/extract.py"
        assert sha(path) == lock["feature_extractor"]
        spec = importlib.util.spec_from_file_location("extract_third_panel", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        module.CANDIDATES = ROOT
        module.extract(TAG, ROOT / "data")
        files = {"panel.npz":ROOT / f"data/{TAG}.npz", "rows.json":SOURCE / "inputs/rows.json",
                 "records_index.json":ROOT / f"records/{TAG}/complete.json",
                 "scores_index.json":ROOT / f"scores/{TAG}/complete.json",
                 "feature_index.json":ROOT / f"data/{TAG}.json", "lock.json":ROOT / "lock.json"}
        for r in read(SOURCE / "inputs/rows.json"):
            name = r["image"] + ".json"
            files["scores/" + name] = ROOT / "scores" / TAG / name
        bundle = ROOT / "release"
        bundle.mkdir(exist_ok=True)
        for rel, src in files.items():
            out = bundle / rel
            out.parent.mkdir(parents=True, exist_ok=True)
            if not out.exists():
                os.link(src, out)
            assert sha(out) == sha(src)
        save(bundle / "manifest.json", dict(cohort_sha256=lock["cohort"],
            files={k:sha(p) for k,p in files.items()}, rows=int(TAG), slots=8*int(TAG),
            remote_archive=str(ROOT), original_gpu_sampler=lock["files"]["code/sample.py"],
            original_frozen_scorer=lock["files"]["code/score.py"], original_pool_reader=lock["reader"],
            original_pool_inputs=lock["original_manifest"], runtime_lock=sha(ROOT / "lock.json")))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("seal", "sample", "score", "extract"))
    run(parser.parse_args().stage)
