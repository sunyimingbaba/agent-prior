"""Score only new R1 predictions and pair them with the verified R2/R3 observations."""
import gzip
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
import sys

import numpy as np
import torch

SOURCE = Path(__file__).resolve().parents[2]
STAGE = SOURCE.parent
REPORTS = STAGE.parent
REFERENCE = STAGE / "first_round/evaluation"
CORE = STAGE / "image_only/code"
sys.path[:0] = [
    str(CORE),
    str(REPORTS / "E3_UCM候选来源与单次检索推进_20261125/code"),
    str(REPORTS / "E3_R3改选收益校准与双批首句验证_20261126/targeted/code"),
]
spec = spec_from_file_location("fixed_retrieval_score", CORE / "score.py")
core = module_from_spec(spec)
spec.loader.exec_module(core)
read, dump, sha = core.read, core.dump, core.sha


def historical(source):
    with gzip.open(source, "rt") as stream:
        rows = [json.loads(line) for line in stream]
    keyed = {(r["seed"], r["arm"], r["panel"], r["image"]): r for r in rows}
    assert len(keyed) == len(rows) == 4 * (210 + 106 + 164)
    return keyed


def compare_panels(values, panels, old, original):
    output = {}
    for panel, rows in panels.items():
        models = {"r1": values[panel], "r2": {}, "strict": {}}
        for arm in ("r2", "strict"):
            for seed in "ab":
                found = [old[seed, arm, panel, row["image"]] for row in rows]
                assert [r["rgb"] for r in found] == [r["rgb_sha256"] for r in rows]
                models[arm][seed] = {
                    metric: np.array([r["metrics"][metric] for r in found], dtype=float)
                    for metric in models["r1"][seed]
                }
        units = [r["image"] if panel == "official" else r["pair"] for r in rows]
        deltas = {}
        for new, baseline in (("r2", "r1"), ("strict", "r2")):
            deltas[new + "_minus_" + baseline] = {
                seed: {metric: value - models[baseline][seed][metric]
                       for metric, value in models[new][seed].items()}
                for seed in "ab"
            }
        summarize = core.extra_stats if panel == "extra164" else core.summary_by_seed
        cells = {arm: summarize(data, units) for arm, data in {**models, **deltas}.items()}
        for entry in ("r2", "strict", "strict_minus_r2"):
            assert cells[entry].keys() == original[panel][entry].keys()
            for metric, estimate in cells[entry].items():
                for field in ("mean", "interval", "seeds"):
                    np.testing.assert_allclose(estimate[field], original[panel][entry][metric][field], atol=1e-10)
        output[panel] = dict(images=len(rows), units=len(set(units)), **cells)
    return output


def main(root):
    verified = read(REFERENCE / "results/complete.json")
    assert all(sha(REFERENCE / f) == h for f, h in verified["files"].items())
    assert sha(CORE / "score.py") == verified["scorer"]
    lock = read(root / "inputs/manifest.json")
    assert lock["reference"] == sha(REFERENCE / "inputs/manifest.json")
    assert lock["score_inputs"] == read(REFERENCE / "inputs/manifest.json")["score_inputs"]
    assert all(sha(REPORTS / f) == h for f, h in lock["score_inputs"].items())
    server = read(root / "inputs/server_lock.json")
    assert server["manifest"] == sha(root / "inputs/manifest.json")
    assert sha(root / "feedback_verified.json") == server["feedback"] == verified["files"]["feedback_verified.json"]
    assert sha(root / "inputs/roster.json") == verified["files"]["inputs/roster.json"]
    roster = read(root / "inputs/roster.json")
    feedback = read(root / "feedback_verified.json")["checks"]
    gallery = read(core.FORM / "inputs/ucm.json")
    ids = {r["rgb_sha256"]: i for i, r in enumerate(gallery)}
    fine = [r for r in read(core.FINE / "inputs/panel.json") if r["rgb_sha256"] in ids]
    extension = read(core.OLD / "extra164/inputs/rows.json")
    panels = dict(official=gallery, first106=fine, extra164=extension)
    assert [len(r) for r in panels.values()] == [210, 106, 164]
    native = torch.load(core.FORM / "results/ucm_text.pt", weights_only=True)
    hard = torch.load(core.FINE / "records/text.pt", weights_only=True)
    ext_text = torch.load(core.OLD / "extra164/inputs/texts.pt", weights_only=True)
    columns = native["caption_order"].numpy().reshape(210, 5)
    pinned = read(REFERENCE / "archives/index.json")
    assets, observations = {}, []
    values = {panel: {} for panel in panels}
    (root / "archives").mkdir(exist_ok=True)
    (root / "results").mkdir(exist_ok=True)
    for seed in "ab":
        tag = seed + "_r1"
        features = {}
        for panel, rows in (("official", gallery), ("extra", extension)):
            subset = [r for r in roster if r["panel"] == panel]
            assert [r["rgb"] for r in subset] == [r["rgb_sha256"] for r in rows]
            features[panel], asset = core.inspect(root, tag, panel, subset, lock, server, feedback)
            matched = pinned[seed + "_r2_" + panel]
            for key in ("template", "first_input_token_hashes", "torch", "device", "cuda"):
                assert asset[key] == matched[key], (tag, panel, key, asset[key], matched[key])
            assets[tag + "_" + panel] = asset
        values["official"][seed] = core.calculate("official", features["official"], gallery)
        values["first106"][seed] = core.details(features["official"], fine, ids, columns, native, hard)
        values["extra164"][seed] = core.metrics_extra(extension, ext_text, features["extra"])
        for panel, rows in panels.items():
            for i, row in enumerate(rows):
                metrics = {k: float(v[i]) if np.isfinite(v[i]) else None
                           for k, v in values[panel][seed].items()}
                observations.append(dict(seed=seed, arm="r1", panel=panel, image=row["image"],
                                         rgb=row["rgb_sha256"], metrics=metrics))
    old = historical(REFERENCE / "results/逐图指标.jsonl.gz")
    original = read(REFERENCE / "results/单次检索.json")
    result = compare_panels(values, panels, old, original)
    dump(root / "archives/index.json", assets)
    dump(root / "results/三组奖励单次检索.json", result)
    with gzip.open(root / "results/R1逐图指标.jsonl.gz", "wt", encoding="utf8") as stream:
        for row in observations:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    files = ("archives/index.json", "results/三组奖励单次检索.json", "results/R1逐图指标.jsonl.gz")
    dump(root / "results/complete.json", dict(predictions=748, baseline=sha(REFERENCE / "results/complete.json"),
                                             files={f: sha(root / f) for f in files}, scorer=sha(Path(__file__))))


if __name__ == "__main__":
    torch.set_num_threads(1)
    main(Path(sys.argv[1]).resolve())
