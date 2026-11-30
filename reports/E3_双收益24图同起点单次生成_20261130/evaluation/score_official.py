"""Use the original gallery, D/E readout and paired resampling on one matched start."""
from pathlib import Path
import argparse
import gzip
import json
import sys
from importlib.util import module_from_spec, spec_from_file_location
import numpy as np
import torch


HERE = Path(__file__).resolve().parent
REPORTS = HERE.parents[1]
OLD = REPORTS / 'E3_仅据图像的单次检索与双向困难奖励_20261128'
REF = OLD / "first_round/evaluation"
CORE = OLD / "image_only/code"
sys.path[:0] = [str(CORE), str(REPORTS / "E3_UCM候选来源与单次检索推进_20261125/code"),
                str(REPORTS / "E3_R3改选收益校准与双批首句验证_20261126/targeted/code")]
spec = spec_from_file_location("old_score_official", CORE / "score.py")
core = module_from_spec(spec)
spec.loader.exec_module(core)
from run_stage import boot
read, dump, sha = core.read, core.dump, core.sha


def inputs():
    verified = read(REF / "results/complete.json")
    assert all(sha(REF / f) == h for f, h in verified["files"].items())
    assert sha(CORE / "score.py") == verified["scorer"]
    locked = read(REF / "inputs/manifest.json")["score_inputs"]
    assert all(sha(REPORTS / f) == h for f, h in locked.items())
    gallery = read(core.FORM / "inputs/ucm.json")
    ids = {r["rgb_sha256"]: i for i,r in enumerate(gallery)}
    fine = [r for r in read(core.FINE / "inputs/panel.json") if r["rgb_sha256"] in ids]
    assert len(ids) == 210 and len(fine) == 106 and len({r["pair"] for r in fine}) == 53
    native = torch.load(core.FORM / "results/ucm_text.pt", weights_only=True)
    hard = torch.load(core.FINE / "records/text.pt", weights_only=True)
    cols = native["caption_order"].numpy().reshape(210,5)
    return {"official":gallery, "first106":fine}, (ids,cols,native,hard)


def measure(visual, panels, assets):
    return {"official":core.calculate("official",visual,panels["official"]),
            "first106":core.details(visual,panels["first106"],*assets)}


def replay_reference(panels, assets):
    path = REF / "records/a_strict/official/features.pt"
    cp = read(path.parent / "complete.json")
    assert sha(path) == cp["features"]
    vec = torch.load(path,weights_only=True,map_location="cpu")
    assert vec["images"] == [r["image"] for r in panels["official"]]
    original = measure(vec["features"],panels,assets)
    with gzip.open(REF / "results/逐图指标.jsonl.gz","rt") as f:
        previous = [json.loads(line) for line in f]
    rows = {(r["panel"],r["image"]):r for r in previous if r["seed"]=="a" and r["arm"]=="strict"}
    assert len(rows) == 480
    reference = read(REF / "results/单次检索.json")
    for panel, values in original.items():
        for k,v in values.items():
            historical = [rows[panel,r["image"]]["metrics"][k] for r in panels[panel]]
            np.testing.assert_allclose(v, historical, rtol=0, atol=1e-12)
            np.testing.assert_allclose(v.mean(),reference[panel]["strict"][k]["seeds"][0],rtol=0,atol=1e-12)
    return dict(features=sha(path), results=sha(REF/"results/complete.json"),
                old_strict_A={p:{k:float(z.mean()) for k,z in values.items()} for p,values in original.items()})


def estimates(metrics, labels):
    out={}
    for name,v in metrics.items():
        ci=boot(v,np.ones(len(labels)),labels)
        out[name]=dict(mean=ci["mean"],interval=ci["interval"])
    return out


def score(root, out):
    panels, assets = inputs()
    out.mkdir(exist_ok=True,parents=True)
    replay = replay_reference(panels, assets)
    dump(out / "historical_check.json", replay)
    if root is None:
        return
    server=read(root/"inputs/server_lock.json")
    manifest=read(root/"inputs/manifest.json")
    assert sha(root/"inputs/manifest.json")==server["manifest"]
    assert sha(root/"feedback_verified.json")==server["feedback"]
    assert sha(root/"inputs/roster.json")==manifest["roster"]
    assert manifest["historical_manifest"]==sha(REF/"inputs/manifest.json")
    assert manifest["score_inputs"]==read(REF/"inputs/manifest.json")["score_inputs"]
    rows=read(root/"inputs/roster.json")
    assert rows==[r for r in read(REF/"inputs/roster.json") if r["panel"]=="official"]
    assert [r["rgb"] for r in rows]==[r["rgb_sha256"] for r in panels["official"]]
    train=read(REPORTS/'E3_先验选答的双向召回对照_20261130/training_signal/screened_pairs.json')["selected_images"]
    assert {r["rgb"] for r in train}.isdisjoint(r["rgb"] for r in rows)
    historical = read(REF/"archives/index.json")["a_strict_official"]
    fb=read(root/"feedback_verified.json")["checks"]
    measures={}
    index={}
    (root/"archives").mkdir(exist_ok=True)
    observations=[]
    for arm in ("strict","new"):
        visual,asset=core.inspect(root,arm,"official",rows,manifest,server,fb)
        for key in ("first_input_token_hashes","template","torch","device","cuda"):
            assert asset[key]==historical[key],(arm,key)
        index[arm]=asset
        measures[arm]=measure(visual,panels,assets)
        for panel,ls in panels.items():
            metrics=measures[arm][panel]
            for i,r in enumerate(ls):
                observations.append(dict(seed="a",arm=arm,panel=panel,image=r["image"],rgb=r["rgb_sha256"],
                    metrics={k:float(v[i]) for k,v in metrics.items()}))
    result={}
    for panel,ls in panels.items():
        labels=[r["image"] if panel=="official" else r["pair"] for r in ls]
        strict,new=(measures[arm][panel] for arm in ("strict","new"))
        delta={k:new[k]-v for k,v in strict.items()}
        result[panel]=dict(images=len(labels),units=len(set(labels)),strict=estimates(strict,labels),
                           new=estimates(new,labels),new_minus_strict=estimates(delta,labels))
    dump(out/"summary.json",result)
    dump(out/"archives_index.json",index)
    with gzip.open(out/"逐图指标.jsonl.gz","wt",encoding="utf-8") as f:
        for row in observations:
            f.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+"\n")
    files=["summary.json","逐图指标.jsonl.gz","archives_index.json","historical_check.json"]
    dump(out/"complete.json",dict(predictions=420,start="a",eval_manifest=sha(root/"inputs/manifest.json"),
        files={k:sha(out/k) for k in files},scorer=sha(Path(__file__)),
        archive_root="/private/AGSE_E3_1_rebuild_20261112/joint_selected24_20261130/evaluation/archives"))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--input",type=Path)
    p.add_argument("--output",type=Path,required=True)
    args=p.parse_args()
    torch.set_num_threads(1)
    score(args.input,args.output)
