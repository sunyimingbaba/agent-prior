"""Rebuild frozen native retrieval vectors from the archived eight candidate states per image."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

BASE = Path("/private/AGSE_E3_1_rebuild_20261112")
CANDIDATES = BASE / "image_only_candidates_20261130"
sys.path.insert(0, str(CANDIDATES / "code"))
from layout import SOURCES, QUERY, locked, read, save, sha


@torch.inference_mode()
def extract(tag, output):
    lock = locked()
    source = SOURCES[tag]
    manifests = {
        key: CANDIDATES / key / tag / "complete.json"
        for key in ("records", "scores")
    }
    raw, scored = (read(p) for p in manifests.values())
    assert scored["records"] == sha(manifests["records"])
    lock_hash = sha(CANDIDATES / "lock.json")
    assert raw["lock"] == scored["lock"] == lock_hash
    assert sha(BASE / "aftertool_joint_pool_20261127/scoring/code/pool_reader.py") == lock["reader"]
    native_info = read(source / "inputs/manifest.json")
    for name, digest in native_info["compiled"].items():
        assert sha(source / "inputs" / name) == digest
    original = BASE / "second_answer_5090_20261124/code"
    assert sha(original / "readouts.py") == native_info["readouts_source"]
    assert sha(original / "shared.py") == native_info["shared_source"]
    sys.path.insert(0, str(original))
    from shared import rgb, setup, table
    from readouts import load_model

    setup()
    assert torch.get_num_threads() == 4
    model = load_model(False)
    image_table = table("train")
    bank_file = BASE / "relation_candidates_20261120/native/features.pt"
    assert sha(bank_file) == native_info["native"]
    bank = torch.load(bank_file, map_location="cpu", weights_only=True)
    tokens, features = bank["tokens"], bank["features"]
    even = np.array([int(hashlib.sha256(",".join(map(str, q)).encode()).hexdigest()[-1], 16) % 2 == 0
                     for q in tokens.tolist()])
    assert len(set(map(tuple, tokens.tolist()))) == len(tokens)
    hard = torch.load(source / "inputs/vectors.pt", map_location="cpu", weights_only=True)
    rows = read(source / "inputs/rows.json")
    assert len(rows) == int(tag)
    assert set(raw["files"]) == set(scored["files"]) == {row["image"] for row in rows}
    vectors = []
    for i, row in enumerate(rows):
        name = row["image"]
        trajectory = CANDIDATES / "records" / tag / (name + ".pt")
        score = CANDIDATES / "scores" / tag / (name + ".json")
        assert sha(trajectory) == raw["files"][name]
        assert sha(score) == scored["files"][name]
        prior = torch.load(trajectory, map_location="cpu", weights_only=True)
        historical = read(score)
        assert prior["query"] == QUERY
        assert prior["rgb"] == historical["rgb"] == row["rgb_sha256"]
        assert prior["lock"] == historical["lock"] == lock_hash
        assert historical["source"] == raw["files"][name]
        assert row["captions"] == image_table["caption"][row["row"]].as_py()
        assert len(row["captions"]) == len(row["native_ids"]) == 5
        assert row["alt_ids"] == sorted(set(row["native_ids"]) - {row["native_ids"][0]})
        pixels = model.preprocess(rgb(image_table, row))[None]
        cache = {}
        image_vectors = []
        for state in prior["terminal_hidden"].float().contiguous():
            key = state.numpy().tobytes()
            if key not in cache:
                cache[key] = model.img_embeds(pixels, agent_hidden=state[None])["image_feats"][0]
            image_vectors.append(cache[key])
        image_vectors = torch.stack(image_vectors)
        assert image_vectors.shape == (8, 768) and torch.isfinite(image_vectors).all()
        for j, v in enumerate(image_vectors.double()):
            np.testing.assert_array_equal((hard[name].double() @ v).numpy(), historical["text_scores"][j])
            sims = features.double() @ v
            mask = ~even
            mask[row["native_ids"]] = False
            negatives = sims[mask]
            rr = []
            for col in row["alt_ids"]:
                higher = int((negatives > sims[col]).sum())
                tied = int((negatives == sims[col]).sum())
                rr.append(float(np.mean(1 / np.arange(higher + 1, higher + tied + 2))))
            np.testing.assert_array_equal(rr, historical["rr"][j])
        vectors.append(image_vectors.numpy())
        if i % 10 == 0:
            print(tag, i + 1, name, flush=True)
    ids = np.asarray([r["native_ids"] for r in rows])
    payload = {
        "images": np.array([r["image"] for r in rows]),
        "rgb": np.array([r["rgb_sha256"] for r in rows]),
        "pair": np.array([r["pair"] for r in rows]),
        "side": np.array([r["side"] for r in rows]),
        "caption_ids": ids,
        "captions": np.array([r["captions"] for r in rows]),
        "visual": np.stack(vectors),
        "text": features[ids].numpy(),
    }
    output.mkdir(parents=True, exist_ok=True)
    target = output / (tag + ".npz")
    temporary = output / (tag + ".part.npz")
    np.savez(temporary, **payload)
    temporary.replace(target)
    save(output / (tag + ".json"), dict(npz_sha256=sha(target), bank_sha256=sha(bank_file),
         record_manifest=sha(manifests["records"]), score_manifest=sha(manifests["scores"]),
         rows_sha256=sha(source / "inputs/rows.json"), original_score=sha(CANDIDATES / "code/score.py"),
         candidate_lock=lock_hash, extract_sha256=sha(Path(__file__)), images=len(rows),
         slots=len(rows)*8, native_checkpoint="09ef20e0b354efbf8a7d4d49105cd92e1ae9412b3ea58820961265a065a874dc",
         even_mask_sha256=hashlib.sha256(even.tobytes()).hexdigest(),
         checks=["all candidate hard-text raw dot products exactly matched archive",
                 "all other-caption ranks under historical odd-negative gallery exactly matched archive"],
         arrays={k:list(v.shape) for k,v in payload.items()}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("panel", choices=("98", "118"))
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    extract(args.panel, args.output)
