"""Validate one capped endpoint and decode only its 200 train-side held-out images."""
from collections import Counter
import hashlib
import inspect
from importlib.util import module_from_spec,spec_from_file_location
import json
from pathlib import Path
import sys
import textwrap

ROOT=Path(__file__).resolve().parent
EXPERIMENT=ROOT.parent
BASE=EXPERIMENT.parent
UNCAPPED=BASE/"greedy_margin40"
SEEDS={"a":231000000,"b":231100000,"c":231200000}
PANELS={"110":110, "66":66, "24":24}

def module(label,path):
    spec=spec_from_file_location(label,path)
    result=module_from_spec(spec)
    spec.loader.exec_module(result)
    return result

def main(batch):
    assert batch in SEEDS and EXPERIMENT.name=="greedy_margin40_capped"
    source=BASE/"joint_extended40_20261130/decode/run.py"
    assert hashlib.sha256(source.read_bytes()).hexdigest()=="5102a99d95a3a15fd91665ad2dd37a566ddad5bb60140c8ab4b0015a701554d6"
    common=module("audited_archive",source)
    read,sha,record=common.read,common.sha,common.record
    src=BASE/"greedy_guard24_20261130/decode/runs/guard"
    rows=read(src/"roster.json","14e2b05d27f9a8c375978e2b19e88658291e4722dedb49123ed1d784f2786aae")
    feedback=read(src/"feedback_verified.json","9cb9966e6d22c038b0e5022b92ed227145d9ed443fadf14ffccc4a9d1209f16f")
    assert Counter(r["panel"] for r in rows)==PANELS
    assert len({r["rgb"] for r in rows})==len({r["image"] for r in rows})==len(rows)==200
    assert all(r["split"]=="train" and r["feedback"]==feedback["checks"][r["rgb"]]["feedback"] for r in rows)
    approved="6cf8949caf0755c02096bc6fb2bcbab21ae6ae83ec1ffc5bf19d81947120c4f5"
    roster=read(EXPERIMENT/"inputs/roster.json",approved)["rows"]
    gallery=read(EXPERIMENT/"inputs/rows.json","e59254baf89c0693850dd80458e64d3a703a126151332fcd74845da5dd70d866")
    assert len(gallery)==216 and {r["rgb"] for r in rows}.isdisjoint(s["rgb_sha256"] for s in gallery)
    model=EXPERIMENT/"batches"/batch/"models/margin"
    cp=read(model/"complete.json");steps=read(model/"steps.json",cp["scores"])
    assert cp["seed_base"]==SEEDS[batch] and cp["steps"]==len(roster)==len(steps)==40 and cp["train"]==approved
    assert [s["rng"] for s in steps]==[SEEDS[batch]+1000*j for j in range(40)]
    assert [(s["rgb"],s["image"]) for s in steps]==[(r["rgb_sha256"],r["image"]) for r in roster]
    assert cp["final"]==sha(model/"adapter/adapter_model.safetensors")
    assert cp["initial"]=="31d99b00278ea09070c564a3a6f6799d2bc72259378ff692b3e946318455990a"
    assert cp["lock"]==sha(EXPERIMENT/"training_lock.json")!=sha(UNCAPPED/"training_lock.json")
    assert cp["calibration"]==sha(EXPERIMENT/"calibration.json")
    canonical=common.CANONICAL
    assert sha(canonical)=="2d32151dbc390478854da283b1b46f5e3a094290abefac9b82dbef678de24237"
    local=ROOT/"runs"/batch/"margin"
    record(local/"roster.json",rows)
    record(local/"feedback_verified.json",feedback)
    lock=dict(query=common.QUERY,policies={"margin":dict(adapter=cp["final"],proof=sha(model/"complete.json"))},
              roster=sha(local/"roster.json"),wrapper=sha(Path(__file__)),decoder=sha(canonical),
              seed_base=SEEDS[batch],training_scores=cp["scores"],training_roster=approved,training_lock=cp["lock"])
    record(local/"inputs/manifest.json",lock)
    decoder=module("greedy_train_split",canonical)
    hist=read(BASE/"image_only_pair_reward_20261128/image_only/inputs/server_lock.json",
              "3ab1ccd1798ec09e4a44ac8bca0783751d8d2756cd387117ca05836af974111e")
    for fn in (decoder.policy,decoder.greedy,decoder.reader,decoder.setup):
        assert sha(Path(inspect.getfile(fn)))==hist["functions"][fn.__name__]
    assert sha(decoder.ASSETS/"ucm/ucm_caption_karpathy_label_train.arrow")==hist["arrows"]["train"]
    assert sha(BASE/"source_transfer_2h_20261125/scratch/export/cup_native_trace.pt")==hist["reader"]
    env=dict(hist,manifest=sha(local/"inputs/manifest.json"),feedback=sha(local/"feedback_verified.json"))
    record(local/"inputs/server_lock.json",env)
    decoder.ROOT=local
    decoder.weights=lambda _:model
    decoder.locked=lambda:(lock,rows)
    body=textwrap.dedent(inspect.getsource(decoder.generate));marker='for panel in ("official","extra"):'
    assert body.count(marker)==1
    exec(compile(body.replace(marker,"for panel in "+repr(tuple(PANELS))+":"),str(canonical),"exec"),decoder.__dict__)
    if not (local/"complete.json").is_file():decoder.generate("margin")
    common.ROOT=local
    common.PANELS=PANELS
    results={}
    for panel in PANELS:
        selected=[r for r in rows if r["panel"]==panel]
        results[panel]=common.verify_and_archive(local,"margin",panel,selected,cp["final"],sha(local/"inputs/server_lock.json"))
        record(local/(panel+"_archive.json"),results[panel])
    record(local/"complete.json",results)

if __name__=="__main__":
    main(sys.argv[1])
