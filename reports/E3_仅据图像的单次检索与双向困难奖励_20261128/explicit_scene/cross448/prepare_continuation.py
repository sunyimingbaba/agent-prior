"""Authorize only the shared first-round RSITMD predictions against the two registered UCM gates."""
from pathlib import Path
import json
import hashlib

HERE = Path(__file__).resolve().parent
STAGE = HERE.parents[1]
TARGET = STAGE / "selective_scene/cross448"


def read(p):
    return json.loads(p.read_bytes())


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def main():
    manifest = TARGET / "inputs/manifest.json"
    spec = read(manifest)
    assert all(sha(TARGET / f) == h for f, h in spec["files"].items())
    check = TARGET.parent / "validation/results/独立性核验.json"
    v = read(check)
    assert v["eligible"] == 0 and sha(check) == spec["pixel_proof"]
    assert all(n == 0 for n in v["cross448_per_reason"].values())
    selective = TARGET.parent / "结果.json"
    u = read(selective)
    assert len(u["system_checks"]) == 4 and all(u["system_checks"].values()) and u["system_gain"]
    literal = HERE.parent / "结果.json"
    e = read(literal)
    assert e["joint_system_pass"] and len(e["joint_system_checks"]) == 8 and all(e["joint_system_checks"].values())
    assert read(HERE.parent / "整库mR复核.json")["source"] == sha(literal)
    first_result = STAGE / "first_round/evaluation/results/单次检索.json"
    fusion_result = STAGE / "semantic_fusion/结果.json"
    assert not read(first_result)["joint_pass"] and not read(fusion_result)["system_gain"]
    policies = {}
    for seed in "ab":
        for arm in ("r2", "strict"):
            folder = STAGE / "first_round/models" / f"{seed}_{arm}"
            proof = read(folder / "complete.json")
            assert proof["steps"] == 24 and proof["lock"] == spec["first_train"]
            policies[f"{seed}_{arm}_none"] = dict(adapter=proof["final"], initial=proof["initial"],
                                                 proof=sha(folder / "complete.json"))
    gate = dict(branch="first_round", source="self", first_priors_reused=False,
                lock=sha(manifest), system_gain=True, validation_eligible=0, ucm_result=sha(selective),
                thresholds=spec["calibration"], explicit_protocol=sha(HERE / "独立验证事前口径.md"),
                explicit_result=sha(literal), explicit_calibration=sha(HERE.parent / "校准决定.json"),
                separate_first_reward_result=sha(first_result), separate_fusion_result=sha(fusion_result),
                continuation=sha(Path(__file__)), tags=list(policies), policies=policies)
    target = TARGET / "inputs/gate.json"
    content = json.dumps(gate, indent=2, ensure_ascii=False) + "\n"
    if target.exists():
        assert target.read_text() == content
    else:
        target.write_text(content)


if __name__ == "__main__":
    main()
