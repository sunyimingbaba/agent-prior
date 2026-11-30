"""Matched on-policy RFPO with a frozen starting gallery and one membership update per group."""
from pathlib import Path
import hashlib
import os
import sys
import subprocess
import numpy as np
import torch
from bind import HOME, ORIGINAL, FIRST, TRACE, ARCHIVE, PANELS, REWARD, read, save, seal, sha
from evaluate import evaluate

sys.path[:0] = [str(FIRST/'training'), str(ORIGINAL/'code'), str(TRACE), str(REWARD.parent)]
from batch import generate, signature
from common import QUERY, pixels, tensor_sha
from train import policy, r_format, sequence_logp, matched_scores, G
from shared import setup, table
from reader_client import Reader
from full_traces import trace_batch
from reward import redistribute

TOL = 1e-12


def metric(sim, gold):
    means={k:float(v.mean()) for k,v in evaluate(sim,gold).items()}
    return np.array([np.mean(list(means.values())),means['I2T_R1'],means['T2I_R1']])


def decision(rows, sims, gallery, gold, index, arm):
    ranks=np.array([r['rank'] for r in rows])
    base=matched_scores([r['margin'] for r in rows], 1/(1+ranks))
    hard=np.array([r['ab'] for r in rows])
    top=base==base.max()
    weak=hard.min(1)
    hits=(hard>0).sum(1)
    signal=np.where((hits*top.sum()>hits[top].sum())|top,weak,weak.min())
    strict=redistribute(base,signal,[r['rr'] for r in rows])
    s=int(strict.argmax())
    permitted=[s] if s!=base.argmax() else np.flatnonzero((hard>=hard[s]).all(1)).tolist()
    gallery[index]=sims[s]
    initial=metric(gallery,gold)
    best=initial.copy()
    proposal=s
    alternatives={}
    for k in permitted:
        gallery[index]=sims[k]
        values=metric(gallery,gold)
        alternatives[k]=values.tolist()
        if (values[1:]>=initial[1:]-TOL).all() and values[0]>best[0]+TOL:
            best=values
            proposal=k
    chosen=proposal if arm=='new' else s
    gallery[index]=sims[chosen]
    reward=strict.copy()
    reward[[s,chosen]]=reward[[chosen,s]]
    return reward,dict(retrieval=base.tolist(),strict=strict.tolist(),r2_slot=int(base.argmax()),strict_slot=s,
                       joint_proposal=proposal,winner=chosen,allowed=permitted,visible_before=initial.tolist(),
                       visible_after=metric(gallery,gold).tolist(),alternatives=alternatives)


def param_digest(named):
    h=hashlib.sha256()
    for name,p in named.items():
        h.update(name.encode())
        h.update(p.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def save_tensor(path,obj):
    tmp=path.with_suffix(path.suffix+'.part')
    torch.save(obj,tmp)
    tmp.replace(path)


def compare_raw(raw, other):
    for key in ('query','image','feedback','rng','pixel_values','context_batch_sizes','image_input_token_hash'):
        assert raw[key]==other[key],key
    assert torch.equal(raw['terminal_hidden'],other['terminal_hidden'])
    assert len(raw['context_ids'])==len(other['context_ids'])
    assert all(torch.equal(a,b) for a,b in zip(raw['context_ids'],other['context_ids']))
    assert signature(raw['actions'])==signature(other['actions'])
    for x,y in zip(raw['actions'],other['actions']):
        for a,b in zip(x,y):
            assert all(torch.equal(p,q) for p,q in zip(a['support'],b['support']))


def main(batch):
    from margin import FineReadout,grad_norm
    arm='new'
    references={'a':'joint_extended40_20261130','b':'joint_extended40_b_20261130','c':'joint_extended40_c_20261130'}
    baseline=HOME.parent/references[batch]
    assert sha(HOME/'inputs/roster.json')==sha(baseline/'inputs/roster.json')
    seed_base=read(baseline/'training_lock.json')['seed_base']
    assert seed_base=={'a':231000000,'b':231100000,'c':231200000}[batch]
    assert G==8 and arm in ('strict','new') and os.environ['CUBLAS_WORKSPACE_CONFIG']==':4096:8'
    setup()
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False
    cfg=seal()
    lock=sha(HOME/'training_lock.json')
    inputs=HOME/'inputs'
    roster=read(inputs/'roster.json')['rows']
    assert len(roster)==40 and roster==sorted(roster,key=lambda r:r['rgb_sha256'])
    archive={t:read(ARCHIVE/'records'/t/'complete.json') for t in PANELS}
    fb={t:read(p/'feedback_verified.json')['images'] for t,p in PANELS.items()}
    with np.load(inputs/'gallery.npz') as g:
        gallery=g['sim'].copy()
        gold=g['gold']
        assert len(gallery)==216 and gold.shape==gallery.shape and gold.any(0).all() and gold.any(1).all()
        for r in roster:
            assert g['images'][r['gallery_index']]==r['image']
    out=HOME/'batches'/batch/'models/margin'
    traces=out/'trajectories'
    traces.mkdir(parents=True,exist_ok=True)
    if (out/'complete.json').is_file():
        c=read(out/'complete.json')
        assert c['lock']==lock and c['steps']==len(roster) and c['final']==sha(out/'adapter/adapter_model.safetensors')
        return
    model,proc=policy('R0')
    named={n:p.requires_grad_() for n,p in model.named_parameters() if '.lora_' in n}
    params=list(named.values())
    optim=torch.optim.AdamW(params,lr=5e-6)
    log=[]
    ck=out/'resume.pt'
    if ck.is_file():
        state=torch.load(ck,map_location='cpu',weights_only=True)
        assert state['lock']==lock and state['arm']==arm
        for n,p in named.items():
            p.data.copy_(state['weights'][n].to(p.device))
        optim.load_state_dict(state['opt'])
        log=state['history']
        gallery[:]=state['gallery'].numpy()
        del state
    reader=Reader.__new__(Reader)
    reader.proc=subprocess.Popen(['/private/AGSE_E1_20261110/legacy/env/bin/python','-Bu',str(HOME/'training/reader.py')],
           env=dict(os.environ,CUDA_VISIBLE_DEVICES=''),stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True)
    assert reader.proc.stdout.readline().strip()=='READY'
    images=table('train')
    matched=read(baseline/'models/new/steps.json')
    fine=FineReadout()
    frozen=[(p,p._version) for p in model.parameters() if not p.requires_grad]+[(p,p._version) for p in fine.cup.parameters()]
    assert all(not p.requires_grad for p,_ in frozen)
    assert all('.lora_' in n for n,p in model.named_parameters() if p.requires_grad)
    try:
        for j,r in enumerate(roster):
            if j<len(log):
                continue
            seed=seed_base+1000*j
            name=r['image']
            tag=str(r['panel'])
            image=pixels(images,{k:r[k] for k in ('image','row','rgb_sha256','split')})
            assert r['split']=='train' and r['captions']==images['caption'][r['row']].as_py()
            src=ARCHIVE/'records'/tag/(name+'.pt')
            assert sha(src)==archive[tag]['files'][name]==r['source_record_sha256']
            old=torch.load(src,map_location='cpu',weights_only=True)
            assert (old['adapter'],old['query'],old['rgb'],old['feedback'],old['lock'])==(
                cfg['adapter'],QUERY,r['rgb_sha256'],r['feedback'],archive[tag]['lock'])
            assert (r['feedback'],r['rgb_sha256'])==(fb[tag][name]['feedback'],fb[tag][name]['rgb'])
            assert hashlib.sha256(old['template'].encode()).hexdigest()==cfg['template']
            sample=proc(text=[old['template']],images=[image],return_tensors='pt')
            ref=dict(template=old['template'],first_input_ids=old['context_ids'][0],
                     grid=sample.image_grid_thw,pixel_values_sha=old['pixel_values'])
            assert torch.equal(sample.input_ids,ref['first_input_ids']) and tensor_sha(sample.pixel_values)==old['pixel_values']
            prefix_hash=param_digest(named)
            context,history,states,raw=generate(trace_batch,model,proc,image,r['feedback'],seed,ref)
            raw.update(image=name,step=j+1,rng=seed)
            fmt=np.array([r_format(t[0][1][4]) for t in history],dtype=float)
            scored=reader.score(name,states)
            sims=np.array(scored['sim'])
            rewards,select=decision(scored['items'],sims,gallery,gold,r['gallery_index'],arm)
            total=fmt+rewards
            adv=(total-total.mean())/(total.std(ddof=1)+1e-8)
            compare=j==0
            if compare:
                assert prefix_hash==matched[j]['before_weights']
                compare_raw(raw,torch.load(baseline/'models/new/trajectories'/(name+'.pt'),weights_only=True,map_location='cpu'))
                assert matched[j]['scores']==scored['items'] and matched[j]['reward']==rewards.tolist()
                assert matched[j]['advantage']==adv.tolist()
            optim.zero_grad(set_to_none=True)
            errors=[]
            for i,trajectory in enumerate(history):
                if abs(adv[i])>1e-10:
                    for ci,trace in trajectory:
                        lp,err=sequence_logp(model,context[ci],trace)
                        (-lp*float(adv[i])/G).backward()
                        errors.extend(err)
            rf_norm=grad_norm([p.grad for p in params])
            zero={}
            if j==0:
                # Execute the exact counterfactual step with its separate AdamW state.
                original=[p.detach().cpu().clone() for p in params]
                gradients=[p.grad.clone() if p.grad is not None else None for p in params]
                zero_norm=float(torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True))
                probe=torch.optim.AdamW(params,lr=5e-6)
                if zero_norm>0:probe.step()
                zero_digest=param_digest(named)
                assert zero_norm==matched[0]['norm'] and zero_digest==matched[0]['after_weights']
                zero=dict(norm=zero_norm,after_weights=zero_digest,reference=sha(baseline/'models/new/steps.json'))
                for p,data,g in zip(params,original,gradients):
                    p.data.copy_(data);p.grad=g
                del probe,original,gradients
                assert param_digest(named)==prefix_hash
            grad_ab,details,evidence=fine.measure(model,proc,r,image,sample,params)
            scale=HOME/'calibration.json'
            assert sha(scale)==cfg['frozen_lambda_sha256']
            calibration=read(scale)
            if batch=='a' and j==0:
                assert calibration['before_weights']==prefix_hash and calibration['image']==name
                assert calibration['rf_norm']==rf_norm and calibration['fine_norm']==details['grad_norm']
            global_lam=calibration['coefficient']
            assert global_lam>0 and np.isfinite(global_lam) and details['grad_norm']>0
            lam=min(global_lam,0.25*rf_norm/details['grad_norm'])
            assert np.isfinite(lam) and 0<=lam<=global_lam
            for p,g in zip(params,grad_ab):
                if g is not None:
                    if p.grad is None:p.grad=g.mul(lam)
                    else:p.grad.add_(g,alpha=lam)
            del grad_ab
            norm=float(torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True))
            if norm>0:optim.step()
            assert all(not p.requires_grad and p.grad is None and p._version==v for p,v in frozen)
            post=param_digest(named)
            greedy_path=traces/(name+'.greedy.pt')
            save_tensor(greedy_path,evidence)
            file=traces/(name+'.pt')
            save_tensor(file,raw)
            # Store the raw visible-gallery projections needed to reproduce every choice.
            simfile=traces/(name+'.npy')
            with simfile.open('wb') as f:
                np.save(f,sims)
            log.append(dict(step=j+1,image=name,rgb=r['rgb_sha256'],rng=seed,query=QUERY,format=fmt.tolist(),
                scores=scored['items'],**select,reward=rewards.tolist(),total=total.tolist(),advantage=adv.tolist(),
                norm=norm,rf_norm=rf_norm,margin=details,coefficient=lam,global_coefficient=global_lam,limited=(lam<global_lam),greedy=sha(greedy_path),zero=zero,replay_tokens=len(errors),replay_max_error=max(errors,default=0.),
                before_weights=prefix_hash,after_weights=post,
                trajectory=sha(file),projection=sha(simfile),matched_trajectory_verified=compare,
                tool_paths=sum(len(a)>1 for a in raw['actions'])))
            save_tensor(ck,dict(lock=lock,arm=arm,weights={n:p.detach().cpu() for n,p in named.items()},
                opt=optim.state_dict(),history=log,gallery=torch.from_numpy(gallery)))
            save(out/'steps.json',log)
            print(arm,j+1,name,'strict',select['strict_slot'],'winner',select['winner'],'gradient',norm,flush=True)
    finally:
        reader.close()
    assert [z['image'] for z in log]==[r['image'] for r in roster]
    model.save_pretrained(out/'adapter')
    save(out/'complete.json',dict(lock=lock,initial=cfg['adapter'],final=sha(out/'adapter/adapter_model.safetensors'),
         scores=sha(out/'steps.json'),steps=len(log),train=sha(inputs/'roster.json'),updates=sum(z['norm']>0 for z in log),
         seed_base=seed_base,batch=batch,calibration=sha(HOME/'calibration.json'),gpu=torch.cuda.get_device_name(),cuda=torch.version.cuda,torch=str(torch.__version__)))


if __name__=='__main__':
    main(sys.argv[1])
