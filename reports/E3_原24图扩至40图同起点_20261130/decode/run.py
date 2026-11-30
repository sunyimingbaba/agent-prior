"""Decode one fixed 40-group endpoint once on each of the four registered panels."""
import argparse
from collections import Counter
import hashlib
import inspect
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
import tarfile
import textwrap

ROOT = Path(__file__).resolve().parent
STAGE = ROOT.parent
BASE = STAGE.parent
DEV = BASE / "greedy_guard24_20261130/decode/runs/guard"
FORM = BASE / "joint_selected24_20261130/evaluation"
CANONICAL = BASE / "image_only_pair_reward_20261128/image_only/code/predict.py"
PANELS = {"official": 210, "110": 110, "66": 66, "24": 24}
QUERY = "Describe the visible features of this remote sensing image."
TOKEN = "86854f7db13f34b84b5c7dc446d060f44c1c5b3c70b9b0f07153c65b32c87b95"
TEMPLATE = "3b1ecc1a5ee18fada0f7d2096be28a76894d26962418432fb4a43a4e7a8a601e"


def sha(path):
    with path.open("rb") as src:
        return hashlib.file_digest(src, "sha256").hexdigest()


def read(path, expected=None):
    if expected:
        assert sha(path) == expected, path
    return json.loads(path.read_bytes())


def record(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        assert read(path) == obj, path
        return
    tmp = path.with_suffix(".part")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n")
    tmp.replace(path)


def verify_and_archive(run, tag, panel, selected, adapter, env_hash):
    import torch
    folder = run / "records" / tag / panel
    cp = read(folder / "complete.json")
    rows = [r["image"] for r in selected]
    assert len(rows) == PANELS[panel] and set(rows) == set(cp["images"])
    assert cp["lock"] == env_hash and cp["adapter"] == adapter
    assert cp["query"] == QUERY and cp["template"] == TEMPLATE
    vf = folder / "features.pt"
    assert sha(vf) == cp["features"]
    feats = torch.load(vf, map_location="cpu", weights_only=True)
    assert feats["adapter"] == adapter and feats["images"] == rows
    assert feats["features"].shape == (len(selected), 768)
    members = {"features.pt": cp["features"], "complete.json": sha(folder / "complete.json")}
    calls = []
    for i, row in enumerate(selected):
        name = row["image"]
        p = folder / (name + ".pt")
        assert sha(p) == cp["images"][name]
        t = torch.load(p, map_location="cpu", weights_only=True)
        assert (t["image"], t["rgb"], t["adapter"], t["lock"]) == (name, row["rgb"], adapter, env_hash)
        assert t["actual_query"] == t["query"] == QUERY and t["first_input_ids_sha256"] == TOKEN
        assert t["template"] == TEMPLATE and t["feedback"] == row["feedback"]
        assert all(item == row["feedback"] for item in t["calls"])
        assert t["prior"].shape == (3584,) and torch.isfinite(t["prior"]).all()
        assert torch.equal(feats["features"][i], t["v"]) and torch.isfinite(t["v"]).all()
        members[p.name] = cp["images"][name]
        calls.append(len(t["calls"]))
    dst = ROOT / "archives" / f"{tag}_{panel}.tar.gz"
    dst.parent.mkdir(exist_ok=True)
    if not dst.exists():
        tmp = dst.with_suffix(".part")
        with tarfile.open(tmp, "w:gz", compresslevel=3) as tar:
            for name in sorted(members):
                tar.add(folder / name, arcname=name)
        tmp.replace(dst)
    with tarfile.open(dst, "r|gz") as tar:
        found = {}
        for entry in tar:
            assert entry.isfile() and entry.name not in found
            found[entry.name] = hashlib.file_digest(tar.extractfile(entry), "sha256").hexdigest()
    assert members == found
    return dict(images=len(rows), files=len(members), features=cp["features"], completion=members["complete.json"],
                archive_path=str(dst), archive_sha256=sha(dst), bytes=dst.stat().st_size, adapter=adapter,
                total_tool_calls=sum(calls), image_tool_calls=sum(n > 0 for n in calls),
                template=TEMPLATE, first_input_token_hashes={TOKEN:len(selected)})


def main(tag):
    official = read(FORM / "inputs/roster.json", "2876e565789c40817cc3ff4dbab09a5be6057d64af2b1c63d76a6dd81b69d132")
    heldout = read(DEV / "roster.json", "14e2b05d27f9a8c375978e2b19e88658291e4722dedb49123ed1d784f2786aae")
    rows = official + heldout
    assert Counter(r["panel"] for r in rows) == PANELS
    assert len({r["rgb"] for r in rows}) == len({r["image"] for r in rows}) == 410
    assert all(r["split"] == ("test" if r["panel"] == "official" else "train") for r in rows)
    gallery = read(STAGE / "inputs/rows.json", "e59254baf89c0693850dd80458e64d3a703a126151332fcd74845da5dd70d866")
    trainfile = STAGE / "inputs/roster.json"
    roster = read(trainfile, "6cf8949caf0755c02096bc6fb2bcbab21ae6ae83ec1ffc5bf19d81947120c4f5")["rows"]
    assert len(roster) == 40 and len(gallery) == 216
    assert {r["rgb_sha256"] for r in roster} <= {r["rgb_sha256"] for r in gallery}
    assert {r["rgb"] for r in rows}.isdisjoint(r["rgb_sha256"] for r in gallery)
    feedback = read(FORM / "feedback_verified.json", "3ccf519d3b700278eb1540dd16b07f59e01666d0691df672f3b0e11b3aed0742")["checks"]
    feedback.update(read(DEV / "feedback_verified.json", "9cb9966e6d22c038b0e5022b92ed227145d9ed443fadf14ffccc4a9d1209f16f")["checks"])
    assert all(feedback[r["rgb"]]["feedback"] == r["feedback"] for r in rows)
    run = ROOT / "runs" / tag
    record(run / "roster.json", rows)
    record(run / "feedback_verified.json", {"checks":feedback})
    model = STAGE / "models" / tag
    cp = read(model / "complete.json")
    adapter = sha(model / "adapter/adapter_model.safetensors")
    assert cp["steps"] == 40 and cp["final"] == adapter and cp["train"] == sha(trainfile)
    assert cp["lock"] == sha(STAGE / "training_lock.json") and cp["scores"] == sha(model / "steps.json")
    assert cp["initial"] == "31d99b00278ea09070c564a3a6f6799d2bc72259378ff692b3e946318455990a"
    score = read(FORM / "inputs/manifest.json", "31058b131affe190079c3dd170081dc3e8c00df95a87a6fc715ad12a26062ba2")
    server = read(FORM / "inputs/server_lock.json", "b046bef4312c692f00dd85c1d247f2aae50b120298b62f5227908f4683c13f19")
    assert score["query"] == QUERY and sha(CANONICAL) == "2d32151dbc390478854da283b1b46f5e3a094290abefac9b82dbef678de24237"
    lock = dict(query=QUERY, policies={tag:dict(adapter=adapter, proof=sha(model / "complete.json"))},
                roster=sha(run / "roster.json"), wrapper=sha(Path(__file__)), decoder=sha(CANONICAL),
                score_inputs=score["score_inputs"], training_lock=cp["lock"], training_roster=cp["train"])
    record(run / "inputs/manifest.json", lock)
    record(run / "inputs/server_lock.json", dict(server, manifest=sha(run / "inputs/manifest.json"),
                                                 feedback=sha(run / "feedback_verified.json")))
    spec = spec_from_file_location("canonical_prediction", CANONICAL)
    decoder = module_from_spec(spec)
    spec.loader.exec_module(decoder)
    for fn in (decoder.policy, decoder.greedy, decoder.reader, decoder.setup):
        assert sha(Path(inspect.getfile(fn))) == server["functions"][fn.__name__]
    assert sha(BASE / "source_transfer_2h_20261125/scratch/export/cup_native_trace.pt") == server["reader"]
    for split in ("train", "test"):
        assert sha(decoder.ASSETS / "ucm" / f"ucm_caption_karpathy_label_{split}.arrow") == server["arrows"][split]
    decoder.ROOT = run
    decoder.weights = lambda arm: STAGE / "models" / arm
    decoder.locked = lambda: (lock, rows)
    # Change only the list of panel labels traversed by the frozen greedy decoder.
    marker = 'for panel in ("official","extra"):'
    body = textwrap.dedent(inspect.getsource(decoder.generate))
    assert body.count(marker) == 1
    exec(compile(body.replace(marker, "for panel in " + repr(tuple(PANELS)) + ":"), str(CANONICAL), "exec"), decoder.__dict__)
    if not (run / "complete.json").exists():
        decoder.generate(tag)
    report = {}
    for panel in PANELS:
        selected = [r for r in rows if r["panel"] == panel]
        report[panel] = verify_and_archive(run, tag, panel, selected, adapter, sha(run / "inputs/server_lock.json"))
        record(run / f"{panel}_archive.json", report[panel])
    record(run / "complete.json", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("tag", choices=["strict", "new"])
    main(parser.parse_args().tag)
