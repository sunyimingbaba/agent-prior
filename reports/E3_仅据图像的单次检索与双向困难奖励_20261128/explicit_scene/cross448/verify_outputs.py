"""Verify each remote trajectory and its membership in the compact 448-image feature table."""
from pathlib import Path
import hashlib
import json

import torch

STAGE = Path(__file__).resolve().parents[2]
SOURCE = STAGE / "selective_scene/cross448"


def read(p):
    return json.loads(p.read_bytes())


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def main():
    gate_path = SOURCE / "inputs/gate.json"
    manifest_path = SOURCE / "inputs/manifest.json"
    proof_path = SOURCE / "inputs/verified.json"
    manifest, gate, verified = read(manifest_path), read(gate_path), read(proof_path)
    assert gate["lock"] == sha(manifest_path) and verified["gate"] == sha(gate_path)
    assert all(sha(SOURCE / n) == h for n, h in manifest["files"].items())
    image_proof = read(STAGE / "image_only/feedback_verified.json")
    export_proof = read(STAGE.parent / "source_transfer_2h_20261125/scratch/export/proof.json")
    assert verified["reader"] == export_proof["trace"]
    assert verified["head"] == image_proof["head"] == manifest["head"] and verified["clip"] == image_proof["clip"]
    canonical = read(STAGE / "audit/通用问题与原始输入独立核验.json")
    rows = read(SOURCE / "inputs/roster.json")
    receipt = dict(manifest=sha(manifest_path), gate=sha(gate_path), verified=sha(proof_path),
                   script=sha(Path(__file__)), remote_directory=str(SOURCE), groups={})
    assert len(rows) == len({r["rgb"] for r in rows}) == 448
    for tag in gate["tags"]:
        base = SOURCE / "records" / tag
        complete = read(base / "complete.json")
        assert complete["gate"] == sha(gate_path) and complete["verified"] == sha(proof_path)
        assert complete["adapter"] == gate["policies"][tag]["adapter"] and complete["code"] == manifest["cross_generator"]
        assert sha(base / "features.pt") == complete["features"]
        z = torch.load(base / "features.pt", weights_only=True, map_location="cpu")
        assert z["images"] == [r["image"] for r in rows] and z["features"].shape == (448, 768)
        assert torch.isfinite(z["features"]).all() and set(complete["images"]) == set(z["images"])
        for row, vector in zip(rows, z["features"], strict=True):
            path = base / (row["image"] + ".pt")
            assert sha(path) == complete["images"][row["image"]]
            rec = torch.load(path, weights_only=True, map_location="cpu")
            assert rec["image"] == row["image"] and rec["rgb"] == row["rgb"]
            assert rec["query"] == manifest["query"] and rec["evidence_rgb"] is None and rec["label"] == "none"
            assert rec["feedback"] == row["feedback"] == verified["items"][row["rgb"]]["feedback"]
            assert rec["adapter"] == complete["adapter"] and rec["gate"] == complete["gate"]
            assert rec["actions"] and all(c == rec["feedback"] for c in rec["calls"])
            assert rec["tokens"] == canonical["expected_tokens_by_image_size"]["256x256"]["digest"]
            assert rec["template"] == canonical["expected_chat_template_sha256"] and torch.equal(vector, rec["v"])
            assert rec["prior"].shape == (3584,) and torch.isfinite(rec["prior"]).all()
        receipt["groups"][tag] = dict(count=len(rows), features=complete["features"],
                                      complete=sha(base / "complete.json"), adapter=complete["adapter"])
    target = SOURCE / "results/remote_receipt.json"
    target.write_text(json.dumps(receipt, indent=2) + "\n")


if __name__ == "__main__":
    main()
