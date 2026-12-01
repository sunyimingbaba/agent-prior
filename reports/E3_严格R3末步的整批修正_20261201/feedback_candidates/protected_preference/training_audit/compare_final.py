"""Report actual final changes to each preference and deduplicate identical endpoint parameters."""
import math
import sys
from pathlib import Path
import torch
from safetensors import safe_open

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT.parent/"strict_full40_20261201/training"))
import full
read,sha,save=full.prior.read,full.sha,full.save

def path(model):
    return model/"adapter"/full.WEIGHT

def distance(a,b):
    sq=0.;moved=0
    with safe_open(str(a),framework="pt") as x,safe_open(str(b),framework="pt") as y:
        assert x.keys()==y.keys() and len(x.keys())==584
        for k in x.keys():
            d=x.get_tensor(k).double()-y.get_tensor(k).double()
            sq+=d.square().sum().item()
            moved+=bool(torch.count_nonzero(d))
    return dict(l2=sq**.5,changed_tensors=moved)

def main():
    pairs=read(ROOT/"pairs.json")
    assert pairs["reversals"]>0
    ref=read(ROOT/"ref.json")
    ends={a:ROOT/"models"/a for a in ("rank","protected")};models={**ends,"strict":full.MODEL}
    checks={a:read(d/"complete.json") for a,d in ends.items()}
    for a,d in ends.items():
        assert checks[a]["reference"]==sha(ROOT/"ref.json") and checks[a]["final"]==sha(path(d))
        assert checks[a]["final_gaps"]==sha(d/"final_gaps.json")
    distances={a+"-"+b:distance(path(models[a]),path(models[b])) for a,b in [("rank","strict"),("protected","strict"),("protected","rank")]}
    for a,d in ends.items():
        measured=distances[a+"-strict"]["l2"]
        asserted=checks[a]["step_l2"]
        print(a,"checkpoint-vs-training l2",repr(measured),repr(asserted),flush=True)
        assert math.isclose(asserted,measured,rel_tol=1e-13,abs_tol=1e-15)
        assert checks[a]["changed_tensors"]==distances[a+"-strict"]["changed_tensors"]
        distances[a+"-strict"]["difference_from_online_l2"]=measured-asserted
    episodes={a:read(d/"final_gaps.json") for a,d in ends.items()}
    rows=[]
    for j,p in enumerate(pairs["pairs"]):
        base=ref["responses"][j]
        base_gap=base[0]["logp"]-base[1]["logp"]
        record=dict(image=p["image"],kind=p["kind"],slots=p["slots"],reference_rank_oriented_gap=base_gap)
        for a in ends:
            v=episodes[a][j];assert v["image"]==p["image"] and v["chosen"]==p[a+"_chosen"]
            shift=(v["final"][0]["logp"]-v["final"][1]["logp"])-base_gap
            assert abs(shift*(1 if p[a+"_chosen"]==0 else -1)-v["chosen_gap_shift"])<1e-12
            record[a]=dict(rank_oriented_shift=shift,own_preference_shift=v["chosen_gap_shift"],learned_direction=v["chosen_gap_shift"]>0)
        rows.append(record)
    sources={}
    for a in ("rank","protected"):
        if distances[a+"-strict"]["changed_tensors"]==0:sources[a]="strict"
        elif a=="protected" and distances["protected-rank"]["changed_tensors"]==0:sources[a]=sources["rank"]
        else:sources[a]=a
    save(ROOT/"endpoint_comparison.json",dict(sha256={a:sha(path(d)) for a,d in models.items()},distance=distances,
         unique_decode_source=sources,pairs=rows,reversals=pairs["reversals"],anchors=pairs["anchors"]))
if __name__=="__main__":main()
