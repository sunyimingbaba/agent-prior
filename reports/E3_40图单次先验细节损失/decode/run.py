"""Verified one-pass greedy priors per endpoint on the fixed UCM panels."""
from collections import Counter
import hashlib
import inspect
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
import sys
import textwrap

ROOT = Path(__file__).resolve().parent
EXPERIMENT = ROOT.parent
BASE = EXPERIMENT.parent
FIRST = BASE / "joint_extended40_20261130"
MATCHED = {"a": FIRST, "b":BASE / "joint_extended40_b_20261130", "c":BASE / "joint_extended40_c_20261130"}
SEEDS = {"a":231000000,"b":231100000,"c":231200000}
SOURCE = FIRST / "decode/run.py"
COMMON_SHA = "5102a99d95a3a15fd91665ad2dd37a566ddad5bb60140c8ab4b0015a701554d6"
FIRST_ROSTER = "b10409a65857f7f74cc7e9ae542759646d5b37f7e2a69181f4bee8827c95e4b6"
FIRST_FEEDBACK = "15392272896246f7ab83548bd17a1050c3a03be8edd27b6f25b49e3bf8cf1424"
TRAIN_ROSTER = "6cf8949caf0755c02096bc6fb2bcbab21ae6ae83ec1ffc5bf19d81947120c4f5"
PANEL = {"official":210,"110":110,"66":66,"24":24,"fit":40}
FEEDBACK = (
    ("joint_answer_pairs_20261127/fresh98","5f8d3e572e85868fcd22de41576ef333d8658700dd0c3418cea7c58735a997f6"),
    ("hard_reward_calibration_20261127/followup_pool","5175276388db7ca04353949054c8091e4ca184690110fa5a3b6a7b9aeb88b488"),
)


def module(name, path):
    spec = spec_from_file_location(name, path)
    m = module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def main(batch, tag):
    assert batch in SEEDS and tag in ("margin", "new_baseline")
    assert hashlib.sha256(SOURCE.read_bytes()).hexdigest() == COMMON_SHA
    common = module("verified_archiver", SOURCE)
    sha, read, record = common.sha, common.read, common.record
    matched = MATCHED[batch]
    old_run = FIRST / "decode/runs/new"
    roster = read(FIRST/"inputs/roster.json", TRAIN_ROSTER)["rows"]
    assert len(roster) == 40
    fit = [dict(panel="fit", image=r["image"], split=r["split"],row=r["row"],
                rgb=r["rgb_sha256"],feedback=r["feedback"]) for r in roster]
    past_feedback={}
    for d,h in FEEDBACK:
        obs=read(BASE/d/"feedback_verified.json",h)["images"]
        past_feedback.update(obs)
    for r in fit:
        src=past_feedback[r["image"]]
        assert src["rgb"]==r["rgb"] and src["feedback"]==r["feedback"]
    other = read(old_run/"roster.json", FIRST_ROSTER)
    assert len(other)==410
    assert {r["rgb"] for r in other}.isdisjoint(r["rgb"] for r in fit)
    assert {r["image"] for r in other}.isdisjoint(r["image"] for r in fit)
    candidate = tag=="margin"
    active=PANEL if candidate else {"fit":40}
    rows=other+fit if candidate else fit
    assert Counter(r["panel"] for r in rows)==active
    feedback=read(old_run/"feedback_verified.json",FIRST_FEEDBACK)["checks"] if candidate else {}
    feedback.update({r["rgb"]:past_feedback[r["image"]] for r in fit})
    assert all(feedback[r["rgb"]]["feedback"] == r["feedback"] for r in rows)
    model = EXPERIMENT/"batches"/batch/"models/margin" if candidate else matched/"models/new"
    cp = read(model/"complete.json")
    adapter=sha(model/"adapter/adapter_model.safetensors")
    assert cp["initial"]=="31d99b00278ea09070c564a3a6f6799d2bc72259378ff692b3e946318455990a"
    assert cp["final"]==adapter and cp["steps"]==40 and cp["train"]==TRAIN_ROSTER
    cfgfile=(EXPERIMENT if candidate else matched)/"training_lock.json"
    cfg=read(cfgfile,cp["lock"])
    steps=read(model/"steps.json",cp["scores"])
    assert len(steps)==40 and [z["rng"] for z in steps]==[SEEDS[batch]+1000*j for j in range(40)]
    assert [(z["image"],z["rgb"]) for z in steps]==[(r["image"],r["rgb"]) for r in fit]
    if candidate:
        assert cp["seed_base"]==SEEDS[batch]
        assert sha(EXPERIMENT/"inputs/roster.json")==TRAIN_ROSTER
    else:
        assert cfg["seed_base"]==SEEDS[batch]
        base_cp=read(matched/"decode/runs/new/inputs/manifest.json")["policies"]["new"]
        assert base_cp["proof"]==sha(model/"complete.json") and base_cp["adapter"]==adapter
    run_dir = ROOT / "runs" / batch / tag
    record(run_dir/"roster.json",rows)
    record(run_dir/"feedback_verified.json",dict(checks=feedback))
    canonical=common.CANONICAL
    assert sha(canonical)=="2d32151dbc390478854da283b1b46f5e3a094290abefac9b82dbef678de24237"
    hist=read(old_run/"inputs/server_lock.json")
    hist_lock=read(old_run/"inputs/manifest.json",hist["manifest"])
    lock=dict(query=common.QUERY,policies={tag:dict(adapter=adapter,proof=sha(model/"complete.json"))},
              roster=sha(run_dir/"roster.json"),wrapper=sha(Path(__file__)),decoder=sha(canonical),
              training_lock=cp["lock"],training_roster=cp["train"],training_scores=cp["scores"],
              seed_base=SEEDS[batch],score_inputs=hist_lock["score_inputs"])
    record(run_dir/"inputs/manifest.json",lock)
    decoder=module("native_greedy",canonical)
    for fn in (decoder.policy,decoder.reader,decoder.greedy,decoder.setup):
        assert sha(Path(inspect.getfile(fn)))==hist["functions"][fn.__name__]
    assert sha(BASE/"source_transfer_2h_20261125/scratch/export/cup_native_trace.pt")==hist["reader"]
    for split in {r["split"] for r in rows}:
        assert sha(decoder.ASSETS/"ucm"/f"ucm_caption_karpathy_label_{split}.arrow")==hist["arrows"][split]
    environment=dict(hist,manifest=sha(run_dir/"inputs/manifest.json"),feedback=sha(run_dir/"feedback_verified.json"))
    record(run_dir/"inputs/server_lock.json",environment)
    decoder.ROOT=run_dir
    decoder.locked=lambda:(lock,rows)
    decoder.weights=lambda _:model
    body=textwrap.dedent(inspect.getsource(decoder.generate))
    marker='for panel in ("official","extra"):'
    assert body.count(marker)==1
    exec(compile(body.replace(marker,"for panel in "+repr(tuple(active))+":"),str(canonical),"exec"),decoder.__dict__)
    if not (run_dir/"complete.json").exists():
        decoder.generate(tag)
    common.ROOT=run_dir
    common.PANELS=active
    summary={}
    for panel in active:
        payload=common.verify_and_archive(run_dir,tag,panel,[r for r in rows if r["panel"]==panel],
                                          adapter,sha(run_dir/"inputs/server_lock.json"))
        record(run_dir/(panel+"_archive.json"),payload)
        summary[panel]=payload
    record(run_dir/"complete.json",summary)


if __name__=="__main__":
    main(*sys.argv[1:])
