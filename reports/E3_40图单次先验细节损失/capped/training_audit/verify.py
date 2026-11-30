"""Independently project all training trajectories and replay the frozen visible-gallery decisions."""
import hashlib
import json
from fractions import Fraction
from math import comb
from pathlib import Path
import sys
import time
import numpy as np
import torch

HOME = Path(__file__).resolve().parents[1]
BASE = HOME.parent
PANELS = {"98":BASE/"joint_answer_pairs_20261127/fresh98", "118":BASE/"hard_reward_calibration_20261127/followup_pool"}
sys.path.insert(0,str(BASE/"aftertool_joint_pool_20261127/scoring/code"))
import pool_reader

def read(file):
    return json.loads(file.read_bytes())

def sha(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda:f.read(4<<20), b""):
            h.update(chunk)
    return h.hexdigest()

def tensor_matches(a,b):
    if isinstance(a,torch.Tensor):
        assert torch.equal(a,b)
    elif isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:
            tensor_matches(a[k],b[k])
    elif isinstance(a,(list,tuple)):
        assert len(a)==len(b)
        for x,y in zip(a,b):tensor_matches(x,y)
    else:
        assert a==b

def averages(sim,gold):
    result=[]
    for s,g in [(sim,gold),(sim.T,gold.T)]:
        for k in (1,5,10):
            threshold=np.partition(s,s.shape[1]-k,axis=1)[:,-k,None]
            better=s>threshold
            boundary=s==threshold
            hits=(g & better).any(1).astype(float)
            for i in np.flatnonzero((hits==0) & (g & boundary).any(1)):
                available=k-int(better[i].sum())
                n=int(boundary[i].sum())
                misses=n-int((boundary[i]&g[i]).sum())
                hits[i]=1-comb(misses,available)/comb(n,available) if misses>=available else 1
            result.append(float(hits.mean()))
    return np.array([np.mean(result),result[0],result[3]])

def rerank(order, scores):
    """Transfer a sorted score multiset to a new order, averaging each tie block."""
    out=np.empty(len(order))
    values=np.sort(scores)
    for label in np.unique(order):
        members=order==label
        offset=np.count_nonzero(order<label)
        out[members]=values[offset:offset+members.sum()].mean()
    return out

def rewards(items):
    rr=np.array([x["rr"] for x in items])
    ab=np.array([x["ab"] for x in items])
    r2=rerank(np.array([x["margin"] for x in items]), 1/(1+np.array([x["rank"] for x in items])))
    leaders=np.flatnonzero(r2==r2.max())
    hits=(ab>0).sum(1)
    margin=ab.min(1)
    changed=[]
    if rr.shape[1]:
        for i in range(8):
            if i in leaders or hits[i]*len(leaders)<=hits[leaders].sum() or margin[i]<=margin[leaders].max():
                continue
            if all(Fraction(float(rr[i,j]))*len(leaders)>=sum(Fraction(float(rr[k,j])) for k in leaders)
                   for j in range(rr.shape[1])):
                changed.append(i)
    strict=r2.copy()
    if changed:
        subset=np.array([*leaders,*changed])
        strict[subset]=rerank(margin[subset],r2[subset])
    return r2,strict,ab

@torch.inference_mode()
def project(reader,row,states,hard,visible,hidden):
    pixels=reader.native.preprocess(reader.rgb(reader.images,row))[None]
    own=np.array(row["native_ids"])
    altneg=~reader.even & ~hidden
    neg=reader.even.copy()
    altneg[own]=neg[own]=False
    alt=[i for i in row["alt_ids"] if not hidden[i]]
    bank=reader.features
    history={}
    items,vecs=[],[]
    for state in states.float().contiguous():
        key=state.contiguous().numpy().tobytes()
        if key not in history:
            image=reader.native.img_embeds(pixels,agent_hidden=state[None])["image_feats"][0].double()
            score=bank@image
            features=hard@image
            ranked=score[altneg]
            rr=[]
            for j in alt:
                above=int((ranked>score[j]).sum())
                tied=int((ranked==score[j]).sum())
                rr.append(float(np.mean(1/np.arange(1+above,2+above+tied))))
            ranks=int(reader.proxy.score(state.tolist(),row["row"])[0])
            history[key]=(dict(rank=ranks,margin=float(score[own[0]]-score[neg].max()),
                              rr=rr,ab=(features[::2]-features[1::2]).tolist()),image.numpy())
        item,vec=history[key]
        items.append(item)
        vecs.append(vec)
    return items, (np.stack(vecs)@bank.numpy().T)[:,visible]

def run():
    batch=sys.argv[1]
    seed_base={'a':231000000,'b':231100000,'c':231200000}[batch]
    baseline=BASE/({'a':'joint_extended40_20261130','b':'joint_extended40_b_20261130','c':'joint_extended40_c_20261130'}[batch])
    ref=read(baseline/'models/new/steps.json')
    evidence=[]

    inputs=HOME/"inputs"
    manifest=read(inputs/"manifest.json")
    assert all(sha(inputs/p)==v for p,v in manifest["files"].items())
    rows=read(inputs/"roster.json")["rows"]
    pool_reader.SCORING=PANELS["98"]
    reader=pool_reader.Reader()
    from agent.grpo.reward import r_format
    assert torch.get_num_threads()==4
    hard={}
    for tag,p in PANELS.items():
        vec=torch.load(p/"inputs/vectors.pt",map_location="cpu",weights_only=True)
        hard.update({r["image"]:vec[r["image"]][:4].double() for r in rows if r["panel"]==tag})
    with np.load(inputs/"gallery.npz") as d:
        initial=d["sim"];gold=d["gold"];visible=d["visible_ids"];hidden=d["hidden_mask"]
        np.testing.assert_array_equal(d["even_mask"],reader.even)
    output = {"input_manifest":sha(inputs/"manifest.json"),"audit_script":sha(Path(__file__)),"arms":{}}
    histories={}
    for arm in ('new',):
        folder=HOME/"batches"/batch/"models/margin"
        gallery=initial.copy()
        actions=[]
        unchanged_before=[]
        for i,row in enumerate(rows):
            limit=time.monotonic()+1800
            log_path=folder/"steps.json"
            while not log_path.exists() or len(read(log_path))<=i:
                if time.monotonic()>limit:raise RuntimeError(f"missing training step {arm} {i+1}")
                time.sleep(3)
            z=read(log_path)[i]
            name=row["image"]
            assert z["step"]==i+1 and z["image"]==name and z["query"]==manifest["query"] and z["rng"]==seed_base+1000*i
            if i:
                assert prev["after_weights"]==z["before_weights"]
            prev=z
            raw_path = folder/"trajectories"/(name+".pt")
            sim_path = folder/"trajectories"/(name+".npy")
            assert sha(raw_path)==z["trajectory"] and sha(sim_path)==z["projection"]
            raw=torch.load(raw_path,weights_only=True,map_location="cpu")
            assert raw["feedback"]==row["feedback"] and raw["rng"]==z["rng"] and raw["query"]==z["query"]
            fmt=np.array([r_format(path[0]["text"]) for path in raw["actions"]])
            np.testing.assert_array_equal(fmt,z["format"])
            items,sims=project(reader,row,raw["terminal_hidden"],hard[name],visible,hidden)
            assert items==z["scores"], (arm,name,"raw retrieval readout")
            np.testing.assert_array_equal(sims,np.load(sim_path))
            r2,strict,ab=rewards(items)
            np.testing.assert_array_equal(r2,z["retrieval"])
            np.testing.assert_array_equal(strict,z["strict"])
            s=int(strict.argmax())
            assert z["strict_slot"]==s and z["r2_slot"]==r2.argmax()
            allowed=[s] if s!=r2.argmax() else [k for k in range(8) if min(ab[k]-ab[s])>=0]
            assert allowed==z["allowed"]
            index=row["gallery_index"]
            gallery[index]=sims[s]
            before=averages(gallery,gold)
            np.testing.assert_allclose(before,z["visible_before"],atol=1e-13,rtol=0)
            good={s:before}
            for k in allowed:
                gallery[index]=sims[k]
                vals=averages(gallery,gold)
                np.testing.assert_allclose(vals,z["alternatives"][str(k)],atol=1e-13,rtol=0)
                if vals[0]>before[0]+1e-12 and np.all(vals[1:]>=before[1:]-1e-12):
                    good[k]=vals
            best=max(v[0] for v in good.values())
            proposed=min(k for k in good if good[k][0]>=best-1e-12) if best>before[0]+1e-12 else s
            winner=proposed if arm=="new" else s
            assert proposed==z["joint_proposal"] and winner==z["winner"]
            gallery[index]=sims[winner]
            np.testing.assert_allclose(averages(gallery,gold),z["visible_after"],atol=1e-13,rtol=0)
            reward=strict.copy()
            reward[[winner,s]]=reward[[s,winner]]
            total=reward+fmt
            adv=(total-total.mean())/(total.std(ddof=1)+1e-8)
            np.testing.assert_array_equal(reward,z["reward"])
            np.testing.assert_array_equal(total,z["total"])
            np.testing.assert_array_equal(adv,z["advantage"])
            before_total=strict+fmt
            cf=(before_total-before_total.mean())/(before_total.std(ddof=1)+1e-8)
            if winner!=s:
                assert (ab[winner]>=ab[s]).all() and z["visible_after"][0]>before[0]+1e-12
                actions.append(dict(step=i+1,image=name,slot=s,winner=winner,advantage_changed=not np.array_equal(adv,cf)))
            if i==0:
                assert ref[i]['scores']==z['scores'] and ref[i]['advantage']==z['advantage']
                other_raw=torch.load(baseline/'models/new/trajectories'/(name+'.pt'),map_location='cpu',weights_only=True)
                tensor_matches(raw,other_raw)
                assert z['zero']['after_weights']==ref[i]['after_weights'] and z['zero']['norm']==ref[i]['norm']
                unchanged_before.append(i+1)
            assert i==0 or not z['zero']
            f=folder/'trajectories'/(name+'.greedy.pt')
            assert sha(f)==z['greedy']
            probe=torch.load(f,map_location='cpu',weights_only=True)
            _,sim_g=project(reader,row,probe['hidden'][None],hard[name],visible,hidden)
            pix=reader.native.preprocess(reader.rgb(reader.images,row))[None]
            def margin_at(state):
                with torch.no_grad():
                    v=reader.native.img_embeds(pix,agent_hidden=state.float()[None])['image_feats'][0].double()
                    ss=hard[name]@v
                    return (ss[::2]-ss[1::2]).numpy(),v
            m,visual=margin_at(probe['hidden'])
            np.testing.assert_allclose(visual.numpy(),probe['visual'].double().numpy(),atol=1e-5,rtol=1e-5)
            np.testing.assert_allclose(m,z['margin']['ab'],atol=2e-6,rtol=0)
            mloss=lambda m:np.logaddexp(0.,-m/.02).mean()
            assert abs(mloss(m)-z['margin']['loss'])<1e-4
            global_lam=read(HOME/'calibration.json')['coefficient']
            assert z['global_coefficient']==global_lam
            assert z['coefficient']==min(global_lam,.25*z['rf_norm']/z['margin']['grad_norm'])
            assert z['limited']==(z['coefficient']<global_lam)
            if z['rf_norm']==0:
                assert z['coefficient']==0 and z['norm']==0 and z['before_weights']==z['after_weights']
            grad=probe['hidden_gradient'].float()
            assert np.isfinite(m).all() and z['margin']['grad_norm']>0 and torch.isfinite(grad).all() and grad.norm()>0
            rec=dict(step=i+1,ab_error=float(np.max(np.abs(m-z['margin']['ab']))),loss_error=float(abs(mloss(m)-z['margin']['loss'])),
                     same_ab_sign=bool(np.array_equal(m>0,np.array(z['margin']['ab'])>0)))
            if i in (0,39):
                # Symmetric directional finite difference on separate native CPU implementation.
                direction=grad/grad.norm();h=probe['hidden'];eps=.05
                plus=mloss(margin_at(h+eps*direction)[0]);minus=mloss(margin_at(h-eps*direction)[0])
                num=float((plus-minus)/(2*eps)); analytic=float(grad.norm())
                rec.update(derivative_cpu=num,derivative_autograd=analytic)
                assert abs(num-analytic)<max(.00012,.03*analytic),(rec,plus,minus)
            evidence.append(rec)
            if z["norm"]==0:
                assert z["after_weights"]==z["before_weights"]
            print(arm,i+1,flush=True)
        while not (folder/"complete.json").exists():time.sleep(2)
        complete=read(folder/"complete.json")
        log=read(folder/"steps.json");histories[arm]=log
        assert complete["steps"]==len(log)==len(rows)==40 and complete["initial"]==manifest["adapter"]
        assert complete["scores"]==sha(folder/"steps.json") and complete["final"]==sha(folder/"adapter/adapter_model.safetensors")
        assert complete["updates"]==sum(z["norm"]>0 for z in log)
        output["arms"][arm]=dict(rows=len(rows),nonzero_gradients=complete["updates"],
            after_weight_changed=sum(z["before_weights"]!=z["after_weights"] for z in log),
            extra_switches=actions,verified_same_weight_trajectories=unchanged_before,final=complete["final"],
            steps_sha256=complete["scores"])
    assert len(evidence)==40 and all(r['same_ab_sign'] for r in evidence)
    output['greedy_native_checks']=evidence
    output['archive']={}
    for f in sorted(folder.rglob('*')):
        if f.is_file():
            output['archive'][str(f.relative_to(HOME))]=dict(bytes=f.stat().st_size,sha256=sha(f))
    dest=HOME/'batches'/batch/'audit.json'
    tmp=dest.with_suffix('.tmp')
    tmp.write_text(json.dumps(output,ensure_ascii=False,indent=2)+"\n");tmp.replace(dest)
if __name__=='__main__':
    run()
