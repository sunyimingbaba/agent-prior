"""Verify the trajectory seed and then use seed A's exact 410-image decoding and archive checks."""
import argparse
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import hashlib
import json

ROOT = Path(__file__).resolve().parent
STAGE = ROOT.parent
BASE = STAGE.parent
A = BASE / "joint_extended40_20261130"
SEEDS = {"b": 231100000, "c": 231200000}


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def run(seed, arm):
    assert STAGE == BASE / f"joint_extended40_{seed}_20261130"
    decoder_file = A / "decode/run.py"
    assert sha(decoder_file) == "5102a99d95a3a15fd91665ad2dd37a566ddad5bb60140c8ab4b0015a701554d6"
    spec = spec_from_file_location("verified_seed_a_decoder", decoder_file)
    decoder = module_from_spec(spec)
    spec.loader.exec_module(decoder)
    cfg = decoder.read(STAGE / "training_lock.json")
    src = decoder.read(A / "training_lock.json")
    assert cfg["seed_base"] == SEEDS[seed] != src["seed_base"]
    for k in ("inputs", "adapter", "sources", "query", "template", "optimizer", "lr"):
        assert cfg[k] == src[k], k
    for f in ("manifest.json","rows.json","roster.json","gallery.npz"):
        assert sha(STAGE / "inputs" / f) == sha(A / "inputs" / f)
    model = STAGE / "models" / arm
    cp = decoder.read(model / "complete.json")
    stepfile = model / "steps.json"
    steps = decoder.read(stepfile, cp["scores"])
    roster = decoder.read(STAGE / "inputs/roster.json", cp["train"])["rows"]
    assert len(steps) == len(roster) == cp["steps"] == 40
    assert cp["lock"] == sha(STAGE / "training_lock.json")
    assert [r["rng"] for r in steps] == [cfg["seed_base"] + 1000*j for j in range(40)]
    assert [(r["image"],r["rgb"]) for r in steps] == [(r["image"],r["rgb_sha256"]) for r in roster]
    assert cp["final"] == sha(model / "adapter/adapter_model.safetensors")
    assert sha(A / "models" / arm / "adapter/adapter_model.safetensors") != cp["final"]
    run_dir = ROOT / "runs" / arm
    decoder.record(run_dir / "seed_receipt.json", dict(seed=seed, seed_base=cfg["seed_base"], first_rng=steps[0]["rng"],
        last_rng=steps[-1]["rng"], seed_wrapper=sha(Path(__file__)), canonical_wrapper=sha(decoder_file),
        training_lock=cp["lock"], training_log=cp["scores"], adapter=cp["final"], proof=sha(model/"complete.json")))
    decoder.ROOT = ROOT
    decoder.STAGE = STAGE
    decoder.main(arm)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("seed",choices=SEEDS)
    p.add_argument("arm",choices=["strict","new"])
    args = p.parse_args()
    run(args.seed, args.arm)
