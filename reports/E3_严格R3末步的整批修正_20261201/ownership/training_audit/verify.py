"""CPU verification from saved full-batch greedy outputs, archived gradients and adapters."""
import gzip
import json
from pathlib import Path
import sys
import numpy as np
import torch
from safetensors import safe_open

ROOT = Path(__file__).resolve().parents[1]
UNIQUE=ROOT.parent/"strict_full40_20261201"
sys.path.insert(0, str(UNIQUE / "training"))
import full
from bind import BANK
from evaluate import evaluate

read, sha = full.prior.read, full.sha
weights = full.MODEL/"adapter"/full.WEIGHT


def cutoff(scores, positives):
    best = np.where(positives, scores, -np.inf).max(1)
    ranked = np.sort(np.where(positives, -np.inf,scores), axis=1)[:,::-1]
    return np.logaddexp(0., (ranked[:,[0,4,9]]-best[:,None])/.02).mean()


def rank_detail(scores, positives, k_recall):
    best=scores[positives].max()
    above=int((scores>best).sum())
    tied=scores==best
    tied_pos=int((tied & positives).sum())
    tied_neg=int((tied & ~positives).sum())
    return dict(first_possible=above+1,last_possible=above+tied_neg+1,
                expected_first=above+1+tied_neg/(tied_pos+1),positive_ties=tied_pos,
                negative_ties=tied_neg,recall=k_recall)


def metrics(obs, rows, pairs, visible, frozen, positive, features, owners, columns, info, token_ids):
    x = torch.stack([o["visual"] for o in obs]).double().numpy()
    assert [r["image"] for r in rows] == [v["image"] for v in obs]
    projected = frozen.copy()
    ix = [r["gallery_index"] for r in rows]
    projected[ix] = x @ visible.T
    scores=projected[:,columns]
    positive=np.arange(len(info))[:,None]==owners[None,:]
    rec=evaluate(scores,positive)
    i2t,t2i=cutoff(scores,positive),cutoff(scores.T,positive.T)
    margins=np.einsum("nwd,nd->nw",features,x)
    loc=[[m["index"] for m in q["members"]] for q in pairs]
    weaker=np.min(margins[loc],axis=1)
    report=[]
    for i,r in enumerate(info):
        it=rank_detail(scores[i],positive[i],{str(k):rec["I2T_R"+str(k)][i] for k in [1,5,10]})
        captions=[]
        for j in np.where(owners==i)[0]:
            qt=rank_detail(scores[:,j],positive[:,j],{str(k):rec["T2I_R"+str(k)][j] for k in [1,5,10]})
            captions.append(dict(occurrence=int(j),visible_column=int(columns[j]),token_group=int(token_ids[columns[j]]),**qt))
        item=dict(image=r["image"],gallery_index=i,i2t=it,t2i=captions,uses_generated_prior=(i in ix))
        if i in ix:
            z=ix.index(i)
            item.update(AB_margins=margins[z].tolist(),AB_correct=(margins[z]>0).tolist(),AB_count=int((margins[z]>0).sum()))
        report.append(item)
    return dict(mR=np.mean([v.mean() for v in rec.values()]), detail_loss=np.logaddexp(0.,-weaker/.02).mean(),
                rank_loss=(i2t+t2i)/2,ab_correct=(margins>0).sum(),pair_wordings_correct=(weaker>0).sum()), report


def main():
    lock = read(ROOT/"source_lock.json")
    assert sha(ROOT/"实验口径.md") == lock["protocol"]
    pre = read(ROOT/"preregistered.json")
    reuse=read(ROOT/"reuse_lock.json")
    assert sha(ROOT/"实验口径.md")==pre["plan"] and sha(UNIQUE/"training/full.py")==pre["base_implementation"]==reuse["original_runner"]
    assert sha(UNIQUE/"replay_fix/resume_two_heads.py")==reuse["matched_runner"]
    assert sha(ROOT/"training/resume_school.py")==reuse["runner"]
    assert sha(ROOT/"training/occurrence.py")==pre["method"]==reuse["target"]
    assert sha(ROOT/"inputs/visible_occurrences.json")==pre["visible_occurrences"]==reuse["occurrence"]
    assert sha(UNIQUE/"evidence/start/greedy.pt")==reuse["original_start"]==sha(ROOT/"evidence/start/greedy.pt")
    decision = read(ROOT/"training_decision.json")
    assert sha(weights)==decision["initial_sha256"]==full.INITIAL
    info=read(full.SOURCE/"inputs/rows.json")
    occurrence=read(ROOT/"inputs/visible_occurrences.json")
    rows = read(full.SOURCE/"inputs/roster.json")["rows"]
    pairs = read(full.SOURCE/"inputs/pairs.json")
    native = torch.load(BANK,map_location="cpu",weights_only=True)["features"]
    with np.load(full.SOURCE/"inputs/gallery.npz") as f:
        visible, frozen, positive = native[f["visible_ids"]].double().numpy(), f["sim"].copy(), f["gold"].copy()
        token_ids=f["visible_ids"].copy()
        ids={int(t):j for j,t in enumerate(token_ids)}
        owners,columns=map(np.array,zip(*[(i,ids[t]) for i,r in enumerate(info) for t in r["native_ids"] if t in ids]))
        assert len(owners)==len(columns)==656 and len(info)==216 and len(token_ids)==260
        assert owners.tolist()==occurrence["owners"] and columns.tolist()==occurrence["columns"]
        incidence=np.zeros_like(positive);incidence[owners,columns]=True
        assert np.array_equal(incidence,positive)
    targets={key:torch.load(folder/"inputs/vectors.pt",weights_only=True,map_location="cpu") for key,folder in full.prior.PANELS.items()}
    targets=torch.stack([targets[r["panel"]][r["image"]][:4] for r in rows]).double().reshape(40,2,2,-1).numpy()
    features=targets[:,:,0]-targets[:,:,1]
    scans = ["start"]+[trial["tag"] for info in decision["arms"].values() for trial in info["trials"]]
    assert len(scans)==len(set(scans))
    for tag in scans:
        folder = ROOT/"evidence"/tag
        saved = read(folder/"metrics.json")
        assert sha(folder/"greedy.pt")==saved["greedy_sha256"] and sha(folder/"visuals.pt")==saved["visuals_sha256"]
        obs = torch.load(folder/"greedy.pt",weights_only=True,map_location="cpu")
        visual = torch.load(folder/"visuals.pt",weights_only=True,map_location="cpu")
        assert torch.equal(visual["visual"],torch.stack([o["visual"] for o in obs]))
        result,per_image=metrics(obs,rows,pairs,visible,frozen,positive,features,owners,columns,info,token_ids)
        compressed=gzip.compress(("\n".join(json.dumps(record,ensure_ascii=False) for record in per_image)+"\n").encode(),mtime=0)
        dest=ROOT/"training_audit/per_image"/(tag+".jsonl.gz")
        dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(compressed)
        for key,value in result.items():
            assert abs(saved[key]-value)<1e-11,(tag,key,value,saved[key])
    comparisons = {}
    base = decision["initial_metrics"]
    for arm, info in decision["arms"].items():
        for i, trial in enumerate(info["trials"]):
            assert trial["multiplier"] == [1.,.5,.25][i]
            z = trial["metrics"]
            gates = [z["mR"]>base["mR"]+1e-12,z["rank_loss"]<base["rank_loss"]]
            if arm=="joint":
                gates += [z["detail_loss"]<base["detail_loss"], z["ab_correct"]>=base["ab_correct"],
                          z["pair_wordings_correct"]>=base["pair_wordings_correct"]]
            assert all(gates)==all(trial["gates"].values())
            assert all(gates)==(info["accepted"] and i+1==len(info["trials"]))
        assert info["accepted"] or len(info["trials"])==3
        assert sha(Path(info["adapter"])/full.WEIGHT)==info["sha256"]
        comparisons[arm] = dict(trials=len(info["trials"]),adapter_verified=True)
    geometry = read(ROOT/"evidence/gradients/geometry.json")
    raw = {g:torch.load(ROOT/"evidence/gradients"/(g+".pt"),weights_only=True,map_location="cpu",mmap=True) for g in ("rank","detail")}
    assert len(raw["rank"])==len(raw["detail"])==584
    for g in raw:
        assert full.norm(raw[g])==geometry["norms"][g]
        assert all(z["exact_terminal"] and z["relative_hidden_error"]==0 for z in read(ROOT/"evidence/gradients"/(g+".json")))
    for arm,info in decision["arms"].items():
        if not info["accepted"]:
            continue
        with safe_open(str(weights),framework="pt") as initial,safe_open(str(Path(info["adapter"])/full.WEIGHT),framework="pt") as trained:
            for n,rank in raw["rank"].items():
                d=rank/(-geometry["norms"]["rank"])
                if arm=="joint":
                    d=(raw["detail"][n]/(-geometry["norms"]["detail"])+d)/geometry["unit_sum_l2"]
                k=n.replace(".default.",".")
                target=initial.get_tensor(k).double().add_(d,alpha=info["multiplier"]*geometry["step_l2"]).float()
                assert torch.equal(target,trained.get_tensor(k)),n
        comparisons[arm]["weight_reconstruction"]="all 584 exact"
    full.save(ROOT/"training_audit/verified.json",dict(
        evaluated_snapshots=scans,images_per_snapshot=40,full_gallery=[216,656],visible_groups=260,per_image_rankings="216 rows per snapshot with 656 original-owner caption occurrence rankings",
        grad_tensors=584,exact_vjp_terminal_checks=80,metrics_numpy_verified=True,arms=comparisons))


if __name__=="__main__":
    main()
