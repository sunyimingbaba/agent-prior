"""Paired official confirmation of one fixed midpoint versus the two true endpoint decodes."""
from pathlib import Path
import argparse
import gzip
import json
import sys
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
PREVIOUS = ROOT.parent / "E3_双收益24图同起点单次生成_20261130"
sys.path.insert(0,str(PREVIOUS/"evaluation"))
import score_official as original


def main(midfile, out):
    read,sha = original.read,original.sha
    feature = torch.load(midfile,map_location="cpu",weights_only=True)
    assert feature["adapter"] == read(ROOT/"midpoint.json")["final"]
    panels,assets = original.inputs()
    old = PREVIOUS/"evaluation/results"
    lock = read(old/"complete.json")["files"]
    raw = old/"逐图指标.jsonl.gz"
    assert sha(raw)==lock[raw.name]
    assert sha(old/"summary.json")==lock["summary.json"]
    published=read(old/"summary.json")
    assert feature["images"] == [r["image"] for r in panels["official"]]
    assert feature["features"].shape==(210,768) and torch.isfinite(feature["features"]).all()
    mid = original.measure(feature["features"],panels,assets)
    with gzip.open(raw,"rt") as f:
        baseline = {(r["arm"],r["panel"],r["rgb"]):r for r in (json.loads(line) for line in f)}
    results={}; flips={}; scored=[]
    for panel,rows in panels.items():
        labels=[r["pair"] if panel=="first106" else r["image"] for r in rows]
        values=mid[panel]
        results[panel]={"mid":original.estimates(values,labels),"contrasts":{}}
        for i,r in enumerate(rows):
            scored.append(dict(arm="mid",panel=panel,rgb=r["rgb_sha256"],image=r["image"],metrics={k:float(v[i]) for k,v in values.items()}))
        for ref in ("strict","new"):
            oldval={k:np.array([baseline[ref,panel,r["rgb_sha256"]]["metrics"][k] for r in rows]) for k in values}
            for k,v in oldval.items():
                np.testing.assert_allclose(published[panel][ref][k]["mean"],v.mean(),rtol=0,atol=1e-12)
            results[panel][ref]={k:float(v.mean()) for k,v in oldval.items()}
            results[panel]["contrasts"][f"mid-{ref}"]=original.estimates({k:v-oldval[k] for k,v in values.items()},labels)
            if panel=="first106":
                before=np.stack([oldval[k] for k in ("D","E")]);after=np.stack([values[k] for k in ("D","E")])
                flips[ref]={f"{a}_to_{b}":int(np.sum((before==a)&(after==b))) for a in (0,1) for b in (0,1)}
    out.mkdir(parents=True,exist_ok=True)
    data=out/"逐图指标.jsonl.gz"
    with gzip.open(data,"wt") as f:
        for row in scored:
            f.write(json.dumps(row,allow_nan=False)+"\n")
    original.dump(out/"summary.json",dict(panels=results,detail_changes=flips,
                   features=sha(midfile),row_metrics=sha(data),endpoint_metrics=sha(raw),adapter=feature["adapter"]))


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("features",type=Path);p.add_argument("out",type=Path)
    a=p.parse_args();torch.set_num_threads(1);main(a.features,a.out)
