"""Decode the source-RNG experiment on the three training-side holdouts."""
import argparse
from collections import Counter
import inspect
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import textwrap

import torch

ROOT = Path(__file__).resolve().parent
STAGE = ROOT.parent
BASE = STAGE.parent
INITIAL40 = BASE / "joint_extended40_20261130"
DEV = BASE / "greedy_guard24_20261130/decode/runs/guard"
CANONICAL = BASE / "image_only_pair_reward_20261128/image_only/code/predict.py"
ARCHIVE = BASE / "image_only_candidates_20261130/records"
HOLDOUTS = {"110":110, "66":66, "24":24}


def module(name, path):
    spec = spec_from_file_location(name, path)
    m = module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def run(arm):
    assert STAGE.name == "joint_extended40_source_rng_20261130"
    common = module("archive_single_prior", INITIAL40 / "decode/run.py")
    read, sha, record = common.read, common.sha, common.record
    assert sha(INITIAL40/"decode/run.py") == "5102a99d95a3a15fd91665ad2dd37a566ddad5bb60140c8ab4b0015a701554d6"
    rows = read(DEV / "roster.json", "14e2b05d27f9a8c375978e2b19e88658291e4722dedb49123ed1d784f2786aae")
    assert Counter(r["panel"] for r in rows) == HOLDOUTS
    assert {r["split"] for r in rows} == {"train"}
    assert len({r["image"] for r in rows}) == len({r["rgb"] for r in rows}) == 200
    feedback = read(DEV/"feedback_verified.json", "9cb9966e6d22c038b0e5022b92ed227145d9ed443fadf14ffccc4a9d1209f16f")
    assert all(feedback["checks"][r["rgb"]]["feedback"]==r["feedback"] for r in rows)
    train_manifest = read(STAGE/"inputs/manifest.json")
    for f in ("rows.json","roster.json","gallery.npz"):
        assert sha(STAGE/"inputs"/f) == sha(INITIAL40/"inputs"/f) == train_manifest["files"][f]
    gallery = read(STAGE/"inputs/rows.json")
    assert len(gallery)==216 and {r["rgb"] for r in rows}.isdisjoint(r["rgb_sha256"] for r in gallery)
    model = STAGE/"models"/arm
    cp = read(model/"complete.json")
    roster = read(STAGE/"inputs/roster.json",cp["train"])["rows"]
    steps = read(model/"steps.json",cp["scores"])
    assert cp["steps"] == len(steps) == len(roster) == 40
    cfg = read(STAGE/"training_lock.json",cp["lock"])
    assert cp["initial"] == cfg["adapter"] == "31d99b00278ea09070c564a3a6f6799d2bc72259378ff692b3e946318455990a"
    assert cp["final"] == sha(model/"adapter/adapter_model.safetensors")
    assert {r["rgb_sha256"] for r in roster} <= {r["rgb_sha256"] for r in gallery}
    source_values = read(STAGE/"inputs/source_rng.json",cfg["source_rng"])
    assert cfg["seed_source"] == "hashed_R0_candidate_record_rng" and len(source_values) == 40
    source_lock = {}
    for step, r in zip(steps,roster):
        image = r["image"]
        assert (step["image"],step["rgb"]) == (image,r["rgb_sha256"])
        raw_path = ARCHIVE / str(r["panel"]) / (image+".pt")
        assert sha(raw_path) == r["source_record_sha256"]
        raw = torch.load(raw_path,weights_only=True,map_location="cpu")
        assert raw["rgb"] == r["rgb_sha256"] and raw["rng"] == step["rng"] == source_values[image]
        source_lock[image] = dict(rng=step["rng"], source=sha(raw_path))
    run_dir = ROOT / "runs" / arm
    record(run_dir/"seed_receipt.json",dict(adapter=cp["final"],training_lock=cp["lock"],training_log=cp["scores"],
        proof=sha(model/"complete.json"),source_rng_file=sha(STAGE/"inputs/source_rng.json"),bindings=source_lock))
    record(run_dir/"roster.json",rows)
    record(run_dir/"feedback_verified.json",feedback)
    assert sha(CANONICAL) == "2d32151dbc390478854da283b1b46f5e3a094290abefac9b82dbef678de24237"
    lock = dict(query=common.QUERY, policies={arm:dict(adapter=cp["final"],proof=sha(model/"complete.json"))},
                roster=sha(run_dir/"roster.json"), decoder=sha(CANONICAL), wrapper=sha(Path(__file__)),
                training_lock=cp["lock"], source_seed_receipt=sha(run_dir/"seed_receipt.json"))
    record(run_dir/"inputs/manifest.json",lock)
    decoder = module("locked_greedy_decoder",CANONICAL)
    hist = read(BASE/"image_only_pair_reward_20261128/image_only/inputs/server_lock.json",
                  "3ab1ccd1798ec09e4a44ac8bca0783751d8d2756cd387117ca05836af974111e")
    for fn in (decoder.policy,decoder.greedy,decoder.reader,decoder.setup):
        assert sha(Path(inspect.getfile(fn))) == hist["functions"][fn.__name__]
    assert sha(decoder.ASSETS/"ucm/ucm_caption_karpathy_label_train.arrow") == hist["arrows"]["train"]
    assert sha(BASE/"source_transfer_2h_20261125/scratch/export/cup_native_trace.pt") == hist["reader"]
    record(run_dir/"inputs/server_lock.json",dict(manifest=sha(run_dir/"inputs/manifest.json"),
           feedback=sha(run_dir/"feedback_verified.json"),functions=hist["functions"],
           arrows={"train":hist["arrows"]["train"]},reader=hist["reader"]))
    decoder.ROOT = run_dir
    decoder.weights = lambda a: STAGE/"models"/a
    decoder.locked = lambda: (lock,rows)
    marker = 'for panel in ("official","extra"):'
    body = textwrap.dedent(inspect.getsource(decoder.generate))
    assert body.count(marker)==1
    exec(compile(body.replace(marker,"for panel in "+repr(tuple(HOLDOUTS))+":"),str(CANONICAL),"exec"),decoder.__dict__)
    if not (run_dir/"complete.json").exists():
        decoder.generate(arm)
    common.ROOT = ROOT
    out = {}
    for panel in HOLDOUTS:
        selected=[r for r in rows if r["panel"]==panel]
        out[panel] = common.verify_and_archive(run_dir,arm,panel,selected,cp["final"],sha(run_dir/"inputs/server_lock.json"))
        record(run_dir/f"{panel}_archive.json",out[panel])
    record(run_dir/"complete.json",out)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("arm",choices=["strict","new"])
    run(p.parse_args().arm)
