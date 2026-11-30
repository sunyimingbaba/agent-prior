"""Compare each persisted AdamW state and LoRA tensor to the last logged training update."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

from safetensors import safe_open
import torch


def read(path):
    return json.loads(path.read_bytes())


def verify(root, batch, arm):
    folder = root / "batches" / batch / "models" / arm
    complete = read(folder / "complete.json")
    steps = read(folder / "steps.json")
    state = torch.load(folder / "resume.pt", map_location="cpu", weights_only=True, mmap=True)
    # JSON logs serialize integer gallery-slot keys as strings.
    history = json.loads(json.dumps(state["history"], allow_nan=False))
    assert history == steps and state["lock"] == complete["lock"]
    actual_updates = sum(row["after_weights"] != row["before_weights"] for row in steps)
    assert actual_updates == sum(row["norm"] > 0 for row in steps) == complete["updates"]
    groups = state["opt"]["param_groups"]
    assert len(groups) == 1 and groups[0]["lr"] == 5e-6
    states = state["opt"]["state"]
    counts = Counter(int(item["step"]) for item in states.values())
    assert counts and max(counts) == actual_updates and min(counts) > 0
    count = 0
    digest = hashlib.sha256()
    with safe_open(folder / "adapter" / "adapter_model.safetensors", framework="pt") as adapter:
        assert len(adapter.keys()) == len(state["weights"])
        for name, weight in state["weights"].items():
            saved = adapter.get_tensor(name.replace(".default.weight", ".weight"))
            assert saved.dtype == weight.dtype and torch.equal(saved, weight)
            assert torch.isfinite(weight).all()
            digest.update(name.encode())
            digest.update(weight.contiguous().view(torch.uint8).numpy().tobytes())
            count += 1
    assert digest.hexdigest() == steps[-1]["after_weights"]
    return dict(batch=batch,arm=arm, groups=len(steps), weight_changes=actual_updates,
                no_weight_change=len(steps)-actual_updates, adamw_step_histogram=dict(sorted(counts.items())),
                identical_exported_lora_tensors=count, final_training_parameter_sha256=digest.hexdigest(),
                model_sha256=complete["final"], step_history_sha256=complete["scores"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    parser.add_argument("batch", choices="abc")
    parser.add_argument("arm", choices=("rank","joint"))
    args = parser.parse_args()
    result = verify(args.run, args.batch, args.arm)
    target = args.run / "batches" / args.batch / (args.arm + "_optimizer_audit.json")
    temporary = target.with_suffix(".tmp")
    temporary.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(target)
