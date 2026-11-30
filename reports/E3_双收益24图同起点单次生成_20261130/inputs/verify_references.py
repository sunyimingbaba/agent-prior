"""Read back the frozen gallery and each training image's original first-observation record."""
import hashlib
import json
from pathlib import Path
import torch


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    folder = Path(__file__).resolve().parent
    manifests = read(folder / "manifest.json")
    assert all(sha(folder / k) == v for k,v in manifests["files"].items())
    root = folder.parents[1] / "image_only_candidates_20261130"
    candidate_lock = sha(root / "lock.json")
    assert candidate_lock == manifests["original_sources"]["E3_固定问题自然八答的困难奖励验证_20261130/lock.json"]
    rows = read(folder / "roster.json")["rows"]
    observations = []
    for r in rows:
        path = root / "records" / r["panel"] / (r["image"] + ".pt")
        assert sha(path) == r["source_record_sha256"]
        z = torch.load(path, map_location="cpu",weights_only=True)
        assert (z["rgb"], z["image"], z["query"], z["adapter"], z["lock"], z["feedback"]) == (
            r["rgb_sha256"],r["image"],manifests["query"],manifests["adapter"],candidate_lock,r["feedback"])
        assert hashlib.sha256(z["template"].encode()).hexdigest() == manifests["template"]
        assert z["context_ids"][0].ndim == 2 and z["terminal_hidden"].shape == (8,3584)
        assert len(z["pixel_values"]) == len(z["image_input_token_hash"]) == 64
        observations.append(dict(image=r["image"], first_context_length=int(z["context_ids"][0].shape[1]),
                            pixel_values_sha256=z["pixel_values"],input_ids_sha256=z["image_input_token_hash"]))
    result = dict(manifest=sha(folder/"manifest.json"), script=sha(Path(__file__)), candidate_lock=candidate_lock,
                  records=observations)
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__ == "__main__":
    main()
