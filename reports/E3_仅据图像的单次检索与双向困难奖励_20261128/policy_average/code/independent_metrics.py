"""Verify merged-policy metrics from compact features with an independent tie-aware ranker."""
from pathlib import Path
import sys
import json
import argparse

import torch
import numpy as np

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE.parent / "audit"))
from image_metrics import native_metrics, score_inputs, metric
from image_inputs import load, read, sha

def main(features, source, write):
    official, fine, fine_indices, banks, rosters = score_inputs()
    contrasts = read(source)
    ids = {"official": [r["image"] for r in official], "first106":[r["pair"] for r in fine],
           "extra164":[r["pair"] for r in rosters["extra"]]}
    metrics = {}
    hashes = {}
    for arm in ("r2", "strict"):
        adapter = read(BASE / "models" / arm / "complete.json")["final"]
        for panel in ("official", "extra"):
            folder=features/arm/panel
            data=load(folder/"features.pt")
            proof=read(folder/"complete.json")
            assert len(proof["images"])==len(rosters[panel]) and data["images"]==[r["image"] for r in rosters[panel]]
            assert proof["features"]==sha(folder/"features.pt") and data["adapter"]==adapter==proof["adapter"]
            hashes[arm+"_"+panel]=dict(features=proof["features"], manifest=sha(folder/"complete.json"),adapter=adapter)
            result=native_metrics(data["features"],rosters[panel],banks[panel])
            if panel=="official":
                metrics[arm,"official"]={k:result[k] for k in ["I2T_R1","I2T_R5","I2T_R10","T2I_R1","T2I_R5","T2I_R10","mR"]}
                metrics[arm,"first106"]={k:result[k][fine_indices] for k in ["DE","mrr"]}
            else:
                metrics[arm,"extra164"]={k:result[k] for k in ["DE","mrr","mR","I2T_R1","I2T_R5","I2T_R10","T2I_R1","T2I_R5","T2I_R10"]}
    checked=0
    for panel,units in ids.items():
        for arm in ("r2","strict","strict_minus_r2"):
            values=metrics[arm,panel] if arm!="strict_minus_r2" else {
                k:v-metrics["r2",panel][k] for k,v in metrics["strict",panel].items()}
            for key,obs in values.items():
                independent=metric(np.stack([obs]),units,panel=="extra164")
                reference=contrasts[panel][arm][key]
                for field in ("mean","interval"):
                    np.testing.assert_allclose(reference[field],independent[field],atol=1e-12,rtol=0)
                checked+=1
    report=dict(summary_sha256=sha(source),features=hashes,checked_paired_summaries=checked,
                images={"official":len(official),"detail":len(fine),"extra":len(rosters["extra"])},
                estimates_checked="mean and 20000-draw paired 95% interval; both absolute levels and strict-r2")
    write.write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n")
if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("features",type=Path)
    parser.add_argument("summary",type=Path)
    parser.add_argument("out",type=Path)
    args=parser.parse_args()
    torch.set_num_threads(1)
    main(args.features,args.summary,args.out)
