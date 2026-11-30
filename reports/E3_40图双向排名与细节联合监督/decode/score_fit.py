"""Pair the rank-only and joint prescriptions on the original 40 training images."""
import hashlib
import importlib.util
from pathlib import Path
import sys

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT.parent / "E3_40图单次先验细节损失/decode/score_fit.py"
assert hashlib.sha256(REFERENCE.read_bytes()).hexdigest() == "55f5e71988c0645b5df6b4a6ad16b25c1428b5c75547cef36ce1318d3ae16e82"
spec = importlib.util.spec_from_file_location("verified_train_ab", REFERENCE)
ab = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ab)
ab.ROOT = ROOT


def summarize(rows):
    by_batch, paired = {}, []
    hashes = {}
    for batch in "abc":
        margins = {}
        for arm in ("rank", "joint"):
            path = ROOT / "batch" / batch / "fit/outputs" / arm / "ab_fit.json"
            data = ab.read(path)
            hashes[f"{batch}_{arm}"] = ab.sha(path)
            assert [(r["image"], r["rgb"], r["pair"]) for r in data["per_image"]] == [
                (r["image"], r["rgb_sha256"], r["pair"]) for r in rows]
            margins[arm] = np.array([r["margins"] for r in data["per_image"]])
            assert margins[arm].shape == (40, 2) and data["temperature"] == ab.TAU
        rank, joint = margins["rank"], margins["joint"]
        rank_loss = np.logaddexp(0, -rank / ab.TAU)
        joint_loss = np.logaddexp(0, -joint / ab.TAU)
        by_batch[batch] = dict(rank_success=int((rank > 0).sum()), joint_success=int((joint > 0).sum()),
                               flips_up=int(((rank <= 0) & (joint > 0)).sum()), flips_down=int(((rank > 0) & (joint <= 0)).sum()),
                               rank_mean_margin=float(rank.mean()), joint_mean_margin=float(joint.mean()),
                               rank_loss=float(rank_loss.mean()), joint_loss=float(joint_loss.mean()))
        paired.append({"margin": joint - rank, "accuracy": (joint > 0).astype(float) - (rank > 0), "loss": joint_loss - rank_loss})
    pairs = list(dict.fromkeys(r["pair"] for r in rows))
    pair_rows = np.array([[i for i, r in enumerate(rows) if r["pair"] == p] for p in pairs])
    assert pair_rows.shape == (20, 2)
    draws = np.random.default_rng(20261125).integers(20, size=(20000, 20))
    pooled = {}
    for metric in ("margin", "accuracy", "loss"):
        means = np.mean([v[metric] for v in paired], axis=0)
        groups = means[pair_rows].mean(axis=(1, 2))
        pooled[metric] = dict(mean=float(means.mean()), ci=np.quantile(groups[draws].mean(axis=1), [.025, .975]).tolist())
    ab.save(ROOT / "evaluation/train_fit.json",
            dict(contrast="joint - rank", batches=by_batch, pooled=pooled, input_hashes=hashes, scorer=ab.sha(REFERENCE),
                 summary_code=ab.sha(Path(__file__)), temperature=ab.TAU, images=40, questions=80,
                 pairs=20, bootstrap_draws=20000, bootstrap_seed=20261125))


if __name__ == "__main__":
    torch.set_num_threads(1)
    rows, text = ab.load_rows()
    if len(sys.argv) == 3:
        batch, arm = sys.argv[1:]
        assert batch in {"a", "b", "c"} and arm in {"rank", "joint"}
        ab.per(batch, arm, rows, text)
    else:
        summarize(rows)
