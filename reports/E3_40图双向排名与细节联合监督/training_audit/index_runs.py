"""Verify the six compact training archives and assemble their hashes and completion counts."""
import hashlib
import json
from pathlib import Path


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def main(root):
    audit = root / "training_audit"
    lock = sha(root / "training_lock.json")
    protocol = read(root / "training_preregistered.json")
    assert all(sha(root / "training" / name) == value for name, value in protocol["code"].items())
    assert read(root / "training_lock.json")["preregistration"] == sha(root / "training_preregistered.json")
    assert sha(root / "训练协议.md") == protocol["training_protocol"]
    calibration = root / "calibration.json"
    initial = read(root / "training_lock.json")["adapter"]
    rows = {}
    for batch in "abc":
        folder = root / "batches" / batch
        pair = read(folder / "arms_audit.json")
        assert pair["first_group_same_inputs_reward_actual_greedy_and_losses"]
        rows[batch] = {}
        for arm in ("rank", "joint"):
            path = folder / "models" / arm
            stat = read(path / "complete.json")
            native = read(folder / (arm + "_audit.json"))
            optimizer = read(folder / (arm + "_optimizer_audit.json"))
            steps = read(path / "steps.json")
            assert stat["scores"] == sha(path / "steps.json") == optimizer["step_history_sha256"]
            assert stat["lock"] == lock and stat["initial"] == initial and stat["calibration"] == sha(calibration)
            assert stat["steps"] == len(steps) == len(native["greedy_native_checks"]) == 40
            assert stat["final"] == native["arms"][arm]["final"] == optimizer["model_sha256"]
            assert stat["updates"] == optimizer["weight_changes"] == pair["arms"][arm]["updates"]
            assert all(row["coefficient"] == read(calibration)["coefficient"] for row in steps)
            assert all(record["same_ab_sign"] for record in native["greedy_native_checks"])
            rows[batch][arm] = dict(checkpoint_sha256=stat["final"], first_group_image=steps[0]["image"],
                                    seed=stat["seed_base"], archive_files=len(native["archive"]),
                                    optimizer_counters=optimizer["adamw_step_histogram"],
                                    complete_sha256=sha(path/"complete.json"),steps_sha256=stat["scores"],
                                    cpu_audit_sha256=sha(folder/(arm+"_audit.json")),
                                    optimizer_audit_sha256=sha(folder/(arm+"_optimizer_audit.json")),
                                    **pair["arms"][arm])
    output = dict(validation_sources={p.name:sha(p) for p in sorted(audit.glob("*.py"))},
                  preregistration_sha256=sha(root/"training_preregistered.json"),training_lock=lock,
                  calibration_file=sha(calibration),fixed_lambda=read(calibration)["coefficient"],batches=rows)
    (audit/"training_index.json").write_text(json.dumps(output,indent=2,allow_nan=False)+"\n")


if __name__ == "__main__":
    main(Path(__file__).resolve().parents[1])
