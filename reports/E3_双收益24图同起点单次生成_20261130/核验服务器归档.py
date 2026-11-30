"""Verify recoverable training and inference artifacts at a single server run root."""
from pathlib import Path
import argparse
import hashlib
import json


def read(p):
    return json.loads(p.read_bytes())


def digest(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def verify(root):
    lock = root / "training_lock.json"
    train_rows = root / "inputs/roster.json"
    gallery = root / "inputs/gallery.npz"
    manifest = read(root / "inputs/manifest.json")
    assert digest(gallery) == manifest["files"]["gallery.npz"]
    assert digest(train_rows) == manifest["files"]["roster.json"]
    result = dict(server_root=str(root), training_lock=digest(lock), train_roster=digest(train_rows),
                  train_gallery=digest(gallery), arms={})
    for tag in ("strict","new"):
        folder = root / "models" / tag
        state = read(folder / "complete.json")
        assert state["lock"] == result["training_lock"] and state["train"] == result["train_roster"]
        assert state["steps"] == 24 and digest(folder / "steps.json") == state["scores"]
        paths = ["adapter/adapter_model.safetensors","adapter/adapter_config.json","resume.pt",
                 "steps.json","complete.json"]
        assets = {f:dict(sha256=digest(folder/f),bytes=(folder/f).stat().st_size) for f in paths}
        assert assets["adapter/adapter_model.safetensors"]["sha256"] == state["final"]
        for item in read(folder / "steps.json"):
            base = folder / "trajectories"
            assert digest(base / (item["image"]+".pt")) == item["trajectory"]
            assert digest(base / (item["image"]+".npy")) == item["projection"]
        official = root / "evaluation/records" / tag / "official"
        pred = read(official/"complete.json")
        assert pred["adapter"] == state["final"] and len(pred["images"]) == 210
        assert digest(official/"features.pt") == pred["features"]
        assert all(digest(official/(name+".pt")) == sig for name,sig in pred["images"].items())
        tar = root / "evaluation/archives" / f"{tag}_official.tar.gz"
        result["arms"][tag] = dict(origin=state["initial"],assets=assets,training_groups=24,
                                   official_images=210, official_features=pred["features"],archive_sha256=digest(tar),
                                   relative_archive=str(tar.relative_to(root)))
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    args = p.parse_args()
    print(json.dumps(verify(args.root),ensure_ascii=False,indent=2))
