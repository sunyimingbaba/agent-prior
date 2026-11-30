"""Evaluate the matched balanced-roster policies using the same two panels and decoder."""
import argparse
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/"decode"))
import run as pinned

def main(arm):
    tag="balanced_"+arm
    train=ROOT.parents[1]/"detail_balanced24_20261130"
    folder=train/"models"/arm
    cp=pinned.read(folder/"complete.json")
    assert (train/"training.done").exists()
    assert cp["steps"]==24 and cp["initial"]=="31d99b00278ea09070c564a3a6f6799d2bc72259378ff692b3e946318455990a"
    assert pinned.sha(folder/"steps.json")==cp["scores"] and pinned.sha(train/"training_lock.json")==cp["lock"]
    assert pinned.sha(folder/"adapter/adapter_model.safetensors")==cp["final"]
    roster_file=train/"inputs/roster.json"
    assert cp["train"]==pinned.sha(roster_file)
    training=pinned.read(roster_file)["rows"]
    orig=pinned.read(pinned.TRAIN/"inputs/roster.json")["rows"]
    assert len(training)==len({r["rgb_sha256"] for r in training})==24
    assert {r["rgb_sha256"] for r in training}!={r["rgb_sha256"] for r in orig}
    assert [r["image"] for r in training]==[r["image"] for r in pinned.read(folder/"steps.json")]
    original=pinned.prepare
    def prepare(tag):
        manifest, rows=original(tag)
        assert {r["rgb_sha256"] for r in training}.isdisjoint(r["rgb"] for r in rows)
        assert {r["image"] for r in training}.isdisjoint(r["image"] for r in rows)
        proof=dict(wrapper=pinned.sha(Path(__file__)),base=pinned.sha(Path(pinned.__file__)),balanced_input=pinned.sha(roster_file),
                   training_lock=cp["lock"],model_complete=pinned.sha(folder/"complete.json"),model=cp["final"],
                   roster=pinned.sha(ROOT/"roster.json"),ref_roster=pinned.sha(ROOT.parent/"decode/roster.json"))
        assert proof["roster"]==proof["ref_roster"]
        pinned.put(ROOT/"runs"/tag/"model_source.json",proof)
        return manifest,rows
    pinned.ROOT=ROOT
    pinned.weights=lambda name:folder
    pinned.POLICIES={tag:cp["final"]}
    pinned.prepare=prepare
    pinned.main(tag)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("arm",choices=("strict","new"));main(p.parse_args().arm)
