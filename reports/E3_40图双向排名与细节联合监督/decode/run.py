"""Decode and verify one greedy prior on each preregistered UCM image."""
from collections import Counter
import hashlib
import inspect
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import sys
import textwrap

ROOT = Path(__file__).resolve().parent
EXPERIMENT = ROOT.parent
BASE = EXPERIMENT.parent
SOURCE = BASE / "joint_extended40_20261130/decode/run.py"
REFERENCE = BASE / "greedy_margin40/decode/runs/a/margin"
PANELS = {"official": 210, "110": 110, "66": 66, "24": 24, "fit": 40}
SEEDS = {"a": 231000000, "b": 231100000, "c": 231200000}


def module(name, path):
    spec = spec_from_file_location(name, path)
    result = module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def main(batch, arm):
    assert batch in SEEDS and arm in {"rank", "joint"} and EXPERIMENT.name == "greedy_joint_rank40"
    assert hashlib.sha256(SOURCE.read_bytes()).hexdigest() == "5102a99d95a3a15fd91665ad2dd37a566ddad5bb60140c8ab4b0015a701554d6"
    previous = module("verified_archiver", SOURCE)
    read, sha, record = previous.read, previous.sha, previous.record
    hist = read(REFERENCE / "inputs/server_lock.json", "bb796577784dd08b2a199e48db1364ce0b5d872150084e93bc0f821ac158618b")
    hist_manifest = read(REFERENCE / "inputs/manifest.json", hist["manifest"])
    rows = read(REFERENCE / "roster.json", hist_manifest["roster"])
    feedback = read(REFERENCE / "feedback_verified.json", hist["feedback"])
    assert Counter(r["panel"] for r in rows) == PANELS
    assert len({r["image"] for r in rows}) == len({r["rgb"] for r in rows}) == len(rows) == 450
    assert all(r["split"] == ("test" if r["panel"] == "official" else "train") for r in rows)
    assert all(r["feedback"] == feedback["checks"][r["rgb"]]["feedback"] for r in rows)
    train_hash = "6cf8949caf0755c02096bc6fb2bcbab21ae6ae83ec1ffc5bf19d81947120c4f5"
    training = read(EXPERIMENT / "inputs/roster.json", train_hash)["rows"]
    gallery = read(EXPERIMENT / "inputs/rows.json", "e59254baf89c0693850dd80458e64d3a703a126151332fcd74845da5dd70d866")
    assert len(gallery) == 216
    assert {r["rgb"] for r in rows if r["panel"] != "fit"}.isdisjoint(r["rgb_sha256"] for r in gallery)
    assert [r["rgb"] for r in rows if r["panel"] == "fit"] == [r["rgb_sha256"] for r in training]
    model = EXPERIMENT / "batches" / batch / "models" / arm
    cp = read(model / "complete.json")
    steps = read(model / "steps.json", cp["scores"])
    assert cp["arm"] == arm and cp["batch"] == batch and cp["seed_base"] == SEEDS[batch]
    assert cp["steps"] == len(steps) == len(training) == 40
    assert cp["train"] == train_hash and cp["initial"] == "31d99b00278ea09070c564a3a6f6799d2bc72259378ff692b3e946318455990a"
    assert cp["lock"] == sha(EXPERIMENT / "training_lock.json") and cp["calibration"] == sha(EXPERIMENT / "calibration.json")
    assert [(s["step"], s["rgb"], s["image"], s["rng"]) for s in steps] == [
        (i + 1, r["rgb_sha256"], r["image"], SEEDS[batch] + 1000 * i) for i, r in enumerate(training)]
    adapter = sha(model / "adapter/adapter_model.safetensors")
    assert cp["final"] == adapter
    run = ROOT / "runs" / batch / arm
    record(run / "roster.json", rows)
    record(run / "feedback_verified.json", feedback)
    canonical = previous.CANONICAL
    assert sha(canonical) == hist_manifest["decoder"]
    assert hist_manifest["query"] == previous.QUERY
    lock = dict(query=previous.QUERY, policies={arm: dict(adapter=adapter, proof=sha(model / "complete.json"))},
                arm=arm, batch=batch, seed_base=SEEDS[batch], training_lock=cp["lock"], training_scores=cp["scores"],
                roster=sha(run / "roster.json"), training_roster=train_hash, decoder=sha(canonical),
                wrapper=sha(Path(__file__)), score_inputs=hist_manifest["score_inputs"])
    record(run / "inputs/manifest.json", lock)
    env = dict(hist, manifest=sha(run / "inputs/manifest.json"), feedback=sha(run / "feedback_verified.json"))
    record(run / "inputs/server_lock.json", env)
    decoder = module("locked_greedy", canonical)
    for fn in (decoder.policy, decoder.greedy, decoder.reader, decoder.setup):
        assert sha(Path(inspect.getfile(fn))) == hist["functions"][fn.__name__]
    assert sha(BASE / "source_transfer_2h_20261125/scratch/export/cup_native_trace.pt") == hist["reader"]
    for split in ("train", "test"):
        assert sha(decoder.ASSETS / "ucm" / f"ucm_caption_karpathy_label_{split}.arrow") == hist["arrows"][split]
    decoder.ROOT = run
    decoder.weights = lambda _: model
    decoder.locked = lambda: (lock, rows)
    body = textwrap.dedent(inspect.getsource(decoder.generate))
    marker = 'for panel in ("official","extra"):'
    assert body.count(marker) == 1
    exec(compile(body.replace(marker, "for panel in " + repr(tuple(PANELS)) + ":"), str(canonical), "exec"), decoder.__dict__)
    if not (run / "complete.json").exists():
        decoder.generate(arm)
    previous.ROOT, previous.PANELS = run, PANELS
    report = {}
    for panel in PANELS:
        selected = [r for r in rows if r["panel"] == panel]
        report[panel] = previous.verify_and_archive(run, arm, panel, selected, adapter, sha(run / "inputs/server_lock.json"))
        record(run / f"{panel}_archive.json", report[panel])
    record(run / "complete.json", report)


if __name__ == "__main__":
    main(*sys.argv[1:])
