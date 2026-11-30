"""Check where each capped run first diverges from the corresponding fixed-weight run."""
import argparse
import hashlib
import json
from pathlib import Path


def load(path):
    return json.loads(path.read_bytes())


def compare(reference, capped):
    assert len(reference) == len(capped) == 40
    first = None
    matched = []
    for fixed, limited in zip(reference, capped):
        assert (fixed["image"], fixed["rng"]) == (limited["image"], limited["rng"])
        if fixed["before_weights"] != limited["before_weights"]:
            assert first is not None
            continue
        matched.append(limited["step"])
        for key in ("trajectory", "projection", "greedy", "advantage", "rf_norm", "margin", "winner"):
            assert fixed[key] == limited[key], (limited["step"], key)
        if fixed["after_weights"] != limited["after_weights"]:
            assert limited["limited"] and limited["coefficient"] < fixed["coefficient"]
            if first is None:
                first = limited["step"]
        else:
            assert first is None
    assert first is not None and matched == list(range(1, first + 1))
    active = [step for step in capped if step["norm"] > 0]
    ratios = [step["coefficient"] * step["margin"]["grad_norm"] / step["rf_norm"] for step in active]
    assert all(0 < ratio <= .25 + 1e-14 for ratio in ratios)
    return dict(same_start_and_trajectories=matched, first_different_update=first,
                zero_updates=len(capped)-len(active), scaled_nonzero_updates=sum(s["limited"] for s in active),
                total_updates=len(active), min_applied_ratio=min(ratios), max_applied_ratio=max(ratios))


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference", type=Path, default=root.parent)
    reference = parser.parse_args().reference
    by_batch = {}
    for batch in "abc":
        filename = Path("batches") / batch / "models/margin/steps.json"
        fixed = reference / filename
        capped = root / filename
        by_batch[batch] = compare(load(fixed), load(capped))
        by_batch[batch]["fixed_steps_sha256"] = hashlib.sha256(fixed.read_bytes()).hexdigest()
        by_batch[batch]["capped_steps_sha256"] = hashlib.sha256(capped.read_bytes()).hexdigest()
    (root / "training_audit/paired_control.json").write_text(json.dumps(by_batch, indent=2) + "\n")
