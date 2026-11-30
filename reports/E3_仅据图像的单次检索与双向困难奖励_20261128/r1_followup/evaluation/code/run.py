"""Decode the two R1 adapters on the frozen first-round evaluation roster."""
import hashlib
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
FOLLOWUP = ROOT.parent
FIRST = FOLLOWUP.parent / "first_round"
REFERENCE = FIRST / "evaluation"
OLD = FIRST.parent / "image_only"
spec = spec_from_file_location("common_image_predict", OLD / "code/predict.py")
common = module_from_spec(spec)
spec.loader.exec_module(common)
read, dump, sha = common.read, common.dump, common.sha


def write_once(path, data):
    if path.exists():
        assert read(path) == data, path
    else:
        tmp = path.with_suffix(".tmp")
        dump(tmp, data)
        tmp.replace(path)


def prepare():
    pin = read(REFERENCE / "inputs/evaluation_lock.json")
    for root, files in ((REFERENCE, pin["matched_files"]), (OLD, pin["common_files"])):
        assert all(sha(root / name) == digest for name, digest in files.items())
    assert (FOLLOWUP / "training.done").is_file()
    orig = read(REFERENCE / "inputs/manifest.json")
    server = read(REFERENCE / "inputs/server_lock.json")
    assert server["manifest"] == sha(REFERENCE / "inputs/manifest.json")
    assert orig["query"] == pin["query"]
    training_lock = FIRST / "inputs/train_lock.json"
    assert sha(training_lock) == orig["training_lock"]
    train_roster = FIRST / "inputs/roster.json"
    order = [case["image"] for case in read(train_roster)["rows"]]
    lock = hashlib.sha256((sha(training_lock) + sha(FOLLOWUP / "train.py")).encode()).hexdigest()
    policies = {}
    for seed in "ab":
        tag = seed + "_r1"
        model = FOLLOWUP / "models" / tag
        proof = model / "complete.json"
        cp = read(proof)
        assert cp["initial"] == orig["policies"][seed + "_r2"]["initial"]
        assert cp["lock"] == lock and cp["steps"] == cp["scheduled_slots"] == len(order) == 24
        assert cp["train"] == sha(train_roster) and cp["scores"] == sha(model / "steps.json")
        assert cp["final"] == sha(model / "adapter/adapter_model.safetensors")
        assert [row["image"] for row in read(model / "steps.json")] == order
        policies[tag] = dict(adapter=cp["final"], initial=cp["initial"], steps=cp["steps"], proof=sha(proof))
    (ROOT / "inputs").mkdir(exist_ok=True)
    for name in ("inputs/roster.json", "feedback_verified.json"):
        target = ROOT / name
        source = REFERENCE / name
        if not target.exists():
            shutil.copyfile(source, target)
        assert sha(target) == sha(source)
    assert sha(ROOT / "feedback_verified.json") == server["feedback"]
    assert sha(ROOT / "inputs/roster.json") == sha(OLD / "inputs/roster.json")
    manifest = dict(query=pin["query"], policies=policies, training_lock=lock,
                    reference=sha(REFERENCE / "inputs/manifest.json"),
                    score_inputs=orig["score_inputs"])
    path = ROOT / "inputs/manifest.json"
    write_once(path, manifest)
    write_once(ROOT / "inputs/server_lock.json", dict(server, manifest=sha(path)))
    return manifest, read(ROOT / "inputs/roster.json")


if __name__ == "__main__":
    common.ROOT = ROOT
    common.weights = lambda tag: FOLLOWUP / "models" / tag
    common.locked = prepare
    if sys.argv[1] == "verify":
        prepare()
    else:
        common.generate(sys.argv[1])
