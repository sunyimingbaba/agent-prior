"""Run the pinned first-round greedy decoder on its official panel only."""
import argparse
import hashlib
import inspect
import json
from pathlib import Path
from importlib.util import module_from_spec, spec_from_file_location
import textwrap


ROOT = Path(__file__).resolve().parent
STAGE = ROOT.parent
PREVIOUS = STAGE.parent / "image_only_pair_reward_20261128"
REF = PREVIOUS / "first_round/evaluation"
COMMON = PREVIOUS / "image_only"
PIN = "2d32151dbc390478854da283b1b46f5e3a094290abefac9b82dbef678de24237"
START = "31d99b00278ea09070c564a3a6f6799d2bc72259378ff692b3e946318455990a"


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def write_once(path, payload):
    path.parent.mkdir(exist_ok=True, parents=True)
    if path.exists():
        assert read(path) == payload, path
    else:
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
        tmp.replace(path)


def prepare():
    pin = read(REF / "inputs/evaluation_lock.json")
    for folder, mapping in ((COMMON, pin["common_files"]), (REF, pin["matched_files"])):
        assert all(sha(folder / name) == h for name, h in mapping.items())
    orig = read(REF / "inputs/manifest.json")
    server = read(REF / "inputs/server_lock.json")
    assert sha(REF / "inputs/manifest.json") == server["manifest"]
    assert sha(REF / "feedback_verified.json") == server["feedback"]
    rows = [r for r in read(REF / "inputs/roster.json") if r["panel"] == "official"]
    assert len(rows) == len({r["rgb"] for r in rows}) == len({r["image"] for r in rows}) == 210
    assert {r["split"] for r in rows} == {"test"}
    assert orig["query"] == pin["query"]
    feedback = read(REF / "feedback_verified.json")
    assert all(r["feedback"] == feedback["checks"][r["rgb"]]["feedback"] for r in rows)
    write_once(ROOT / "inputs/roster.json", rows)
    write_once(ROOT / "feedback_verified.json", feedback)
    training_roster = STAGE / "inputs/roster.json"
    training = read(training_roster)["rows"]
    assert len(training) == 24 and {r["rgb_sha256"] for r in training}.isdisjoint(r["rgb"] for r in rows)
    training_lock = sha(STAGE / "training_lock.json")
    models, orders = {}, []
    for tag in ("strict", "new"):
        model = STAGE / "models" / tag
        cp = read(model / "complete.json")
        steps = read(model / "steps.json")
        assert cp["steps"] == len(steps) == 24 and cp["initial"] == START
        assert cp["train"] == sha(training_roster) and cp["lock"] == training_lock
        assert [r["image"] for r in steps] == [r["image"] for r in training]
        assert sha(model / "steps.json") == cp["scores"]
        assert sha(model / "adapter/adapter_model.safetensors") == cp["final"]
        orders.append([s["image"] for s in steps])
        assert len(set(orders[-1])) == 24 and set(orders[-1]).isdisjoint(r["image"] for r in rows)
        models[tag] = dict(adapter=cp["final"], proof=sha(model / "complete.json"),
                           train=cp["train"], initial=cp["initial"], steps=len(steps))
    assert orders[0] == orders[1] and models["strict"]["train"] == models["new"]["train"]
    lock = dict(query=pin["query"], policies=models, historical_manifest=server["manifest"],
                score_inputs=orig["score_inputs"], training_lock=training_lock, roster=sha(ROOT / "inputs/roster.json"),
                decoder=sha(COMMON / "code/predict.py"), wrapper=sha(Path(__file__)))
    write_once(ROOT / "inputs/manifest.json", lock)
    write_once(ROOT / "inputs/server_lock.json", dict(server, manifest=sha(ROOT / "inputs/manifest.json"),
                                                      feedback=sha(ROOT / "feedback_verified.json")))
    return lock, rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("tag", choices=("verify","strict","new"))
    tag = p.parse_args().tag
    if tag == "verify":
        prepare()
        return
    original = COMMON / "code/predict.py"
    assert sha(original) == PIN
    spec = spec_from_file_location("original_image_predict", original)
    common = module_from_spec(spec)
    spec.loader.exec_module(common)
    old_server = read(REF / "inputs/server_lock.json")
    for fn in (common.setup, common.reader, common.greedy, common.policy):
        assert sha(Path(inspect.getfile(fn))) == old_server["functions"][fn.__name__]
    assert sha(common.ASSETS / "ucm/ucm_caption_karpathy_label_test.arrow") == old_server["arrows"]["test"]
    assert sha(STAGE.parent / "source_transfer_2h_20261125/scratch/export/cup_native_trace.pt") == old_server["reader"]
    common.ROOT = ROOT
    common.weights = lambda arm: STAGE / "models" / arm
    common.locked = prepare
    # The original decoder iterates a mandatory extra panel and stacks its
    # results, so bind just the official-panel loop in this process.
    source = textwrap.dedent(inspect.getsource(common.generate))
    marker = 'for panel in ("official","extra"):'
    assert source.count(marker) == 1
    exec(compile(source.replace(marker, 'for panel in ("official",):'), str(original), "exec"), common.__dict__)
    common.generate(tag)


if __name__ == "__main__":
    main()
