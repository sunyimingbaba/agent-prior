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
    ref=BASE/'joint_selected24_20261130/models'
    reference={a:read(ref/a/'steps.json') for a in ['strict','new']}
    gates={}
    histories={}
    for arm in ("guard",):
        folder=HOME/"models"/arm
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
            assert z["step"]==i+1 and z["image"]==name and z["query"]==manifest["query"] and z["rng"]==231000000+1000*i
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
            step=i+1
            trigger=step in (5,14,21) and strict[proposed]!=strict[s]
            assert trigger==bool(z['gate'])
            winner=s
            if trigger:
                trials=folder/'trials'/str(step)
                evidence=read(trials/'decision.json')
                assert sha(trials/'decision.json')==z['gate'] and evidence['pre_weights']==z['before_weights']
                masks={}
                gains={}
                for mode,w in [('strict',s),('new',proposed)]:
                    info=evidence['trials'][mode]
                    path=trials/(mode+'_greedy.pt')
                    assert sha(path)==info['greedy_sha'] and sha(trials/(mode+'_state.pt'))==info['state_sha']
                    data=torch.load(path,map_location='cpu',weights_only=True)
                    assert [x['image'] for x in data['rows']]==[v['image'] for v in rows]
                    assert data['weights']==info['weights'] and data['template']==read(HOME/'training_lock.json')['template'] and data['query']==manifest['query']
                    cq=[];mind=[];diff=[]
                    for r,t in zip(rows,data['rows']):
                        assert t['rgb']==r['rgb_sha256'] and t['query']==manifest['query'] and t['calls']==[r['feedback']]*len(t['calls'])
                        assert 1<=len(t['actions'])<=3 and len(t['calls'])<=len(t['actions'])
                        h=t['prior'];v=t['v'].double(); hard_r=hard[r['image']]
                        scores=hard_r@v
                        ab_alt=scores[::2]-scores[1::2]
                        np.testing.assert_allclose(ab_alt.tolist(),t['ab'],atol=2e-14,rtol=0)
                        assert (ab_alt>0).tolist()==t['correct']
                        pixels=reader.native.preprocess(reader.rgb(reader.images,r))[None]
                        with torch.inference_mode():
                            nv=reader.native.img_embeds(pixels,agent_hidden=h.float()[None])['image_feats'][0].double()
                        ref_scores=hard_r@nv
                        ab_ref=ref_scores[::2]-ref_scores[1::2]
                        diff.extend((ab_alt-ab_ref).abs().tolist())
                        mind.extend(((ab_alt>0)==(ab_ref>0)).tolist())
                        cq.extend(t['correct'])
                    assert cq==info['correct'] and len(cq)==48 and info['winner']==w
                    reward_mode=strict.copy()
                    reward_mode[[s,w]]=reward_mode[[w,s]]
                    total_mode=fmt+reward_mode
                    adv_mode=(total_mode-total_mode.mean())/(total_mode.std(ddof=1)+1e-8)
                    np.testing.assert_array_equal(reward_mode,info['reward'])
                    np.testing.assert_array_equal(adv_mode,info['advantage'])
                    masks[mode]=cq
                    gains[mode]=dict(correct=sum(cq),independent_native_mask_agreement=sum(mind),max_native_ab_margin_difference=max(diff))
                lost=[k for k in range(48) if masks['strict'][k] and not masks['new'][k]]
                gained=[k for k in range(48) if masks['new'][k] and not masks['strict'][k]]
                selected='strict' if lost else 'new'
                assert lost==evidence['lost'] and gained==evidence['gained'] and evidence['selected']==z['submitted']==selected
                winner=(s if lost else proposed)
                assert z['after_weights']==evidence['trials'][selected]['weights']
                gates[step]=dict(branches=gains,selected=selected,lost=len(lost),gained=len(gained))
            else:
                assert z['submitted']=='strict' 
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
            for a in ['strict','new']:
                xy=reference[a][i]
                same=z['before_weights']==xy['before_weights']
                assert (a in z['matched_trajectory_verified'])==same
                if same:
                    origin=torch.load(ref/a/"trajectories"/(name+".pt"),map_location="cpu",weights_only=True)
                    tensor_matches(raw,origin)
                    assert xy['scores']==z['scores'] and xy['format']==z['format'] and xy['projection']==z['projection']
                    unchanged_before.append([i+1,a])
                if a in z['matched_update_verified']:
                    assert same and z['advantage']==xy['advantage'] and z['norm']==xy['norm'] and z['after_weights']==xy['after_weights']
            if z["norm"]==0:
                assert z["after_weights"]==z["before_weights"]
            print(arm,i+1,flush=True)
        while not (folder/"complete.json").exists():time.sleep(2)
        complete=read(folder/"complete.json")
        log=read(folder/"steps.json");histories[arm]=log
        assert complete["steps"]==len(log)==24 and complete["initial"]==manifest["adapter"]
        assert complete["scores"]==sha(folder/"steps.json") and complete["final"]==sha(folder/"adapter/adapter_model.safetensors")
        assert complete["updates"]==sum(z["norm"]>0 for z in log)
        output["arms"][arm]=dict(rows=len(rows),nonzero_gradients=complete["updates"],
            after_weight_changed=sum(z["before_weights"]!=z["after_weights"] for z in log),
            extra_switches=actions,verified_same_weight_trajectories=unchanged_before,final=complete["final"],
            steps_sha256=complete["scores"])
    output['gates']=gates
    output['endpoint_matches']=[a for a in reference if complete['final']==sha(ref/a/'adapter/adapter_model.safetensors')]
    assert output['endpoint_matches']==complete['endpoints']
    out=HOME/'training_audit/result.json'
    out.write_text(json.dumps(output,ensure_ascii=False,indent=2)+"\n")

if __name__=="__main__":
    run()
