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


def sample_one(model, proc, reader, images, rec, member, gallery, gold, cfg, step, folder):
    name,idx,seed=rec['image'],member['index'],member['rng']
    assert seed==231000000+1000*idx and rec['split']=='train'
    image=pixels(images,{k:rec[k] for k in ('image','row','rgb_sha256','split')})
    assert rec['captions']==images['caption'][rec['row']].as_py()
    tag=rec['panel']
    file=ARCHIVE/'records'/tag/(name+'.pt')
    assert sha(file)==rec['source_record_sha256']==read(ARCHIVE/'records'/tag/'complete.json')['files'][name]
    saved=torch.load(file,map_location='cpu',weights_only=True)
    assert (saved['adapter'],saved['query'],saved['rgb'],saved['feedback'])==(cfg['adapter'],QUERY,rec['rgb_sha256'],rec['feedback'])
    assert hashlib.sha256(saved['template'].encode()).hexdigest()==cfg['template']
    assert saved['feedback']==read(PANELS[tag]/'feedback_verified.json')['images'][name]['feedback']
    sample=proc(text=[saved['template']],images=[image],return_tensors='pt')
    ref=dict(template=saved['template'],first_input_ids=saved['context_ids'][0],grid=sample.image_grid_thw,
             pixel_values_sha=saved['pixel_values'])
    assert torch.equal(sample.input_ids,ref['first_input_ids']) and tensor_sha(sample.pixel_values)==ref['pixel_values_sha']
    context,history,states,raw=generate(trace_batch,model,proc,image,rec['feedback'],seed,ref)
    raw.update(image=name,step=step,rng=seed,index=idx,side=member['side'])
    fmt=np.array([r_format(t[0][1][4]) for t in history],dtype=float)
    scored=reader.score(name,states)
    sims=np.asarray(scored['sim'])
    reward,decision_info=decision(scored['items'],sims,gallery,gold,rec['gallery_index'],'new')
    total=fmt+reward
    advantage=(total-total.mean())/(total.std(ddof=1)+1e-8)
    errors=[]
    for adv,traj in zip(advantage,history):
        if abs(adv)>1e-10:
            for ci,trace in traj:
                lp,error=sequence_logp(model,context[ci],trace)
                (-lp*float(adv)/(2*G)).backward()
                errors.extend(error)
    file=folder/(name+'.pt')
    save_tensor(file,raw)
    projection=folder/(name+'.npy')
    with projection.open('wb') as out:
        np.save(out,sims)
    record=dict(**member,rgb=rec['rgb_sha256'],query=QUERY,format=fmt.tolist(),scores=scored['items'],
                **decision_info,reward=reward.tolist(),total=total.tolist(),advantage=advantage.tolist(),
                trajectory=sha(file),projection=sha(projection),rfpo_replay_tokens=len(errors),
                rfpo_replay_error=max(errors,default=0.),tool_paths=sum(len(v)>1 for v in raw['actions']))
    return record,image,sample


def tensor_digest(tensors):
    digest=hashlib.sha256()
    for tensor in tensors:
        if tensor is None:
            digest.update(b'none')
        else:
            digest.update(tensor.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def main(arm):
    from margin import FineReadout,grad_norm
    assert arm in ('rank','pair') and G==8 and os.environ['CUBLAS_WORKSPACE_CONFIG']==':4096:8'
    setup()
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False
    cfg=seal()
    lock=sha(HOME/'training_lock.json')
    inputs=HOME/'inputs'
    roster=read(inputs/'roster.json')['rows']
    pairs=read(inputs/'pairs.json')
    assert len(pairs)==20 and len(roster)==40 and sorted(m['index'] for pair in pairs for m in pair['members'])==list(range(40))
    assert [p['pair'] for p in pairs]==list(dict.fromkeys(row['pair'] for row in roster))
    assert sha(inputs/'roster.json')==sha(HOME.parent/'greedy_joint_rank40/inputs/roster.json')
    with np.load(inputs/'gallery.npz') as g:
        gallery=g['sim'].copy();gold=g['gold']
        assert gallery.shape==gold.shape==(216,260)
        assert all(row['image']==g['images'][row['gallery_index']] for row in roster)
    out=HOME/'batches/a/models'/arm
    traces=out/'trajectories'
    traces.mkdir(parents=True,exist_ok=True)
    if (out/'complete.json').is_file():
        done=read(out/'complete.json')
        assert done['lock']==lock and done['steps']==20 and done['final']==sha(out/'adapter/adapter_model.safetensors')
        assert done['scores']==sha(out/'steps.json')
        return
    lam=read(HOME/'calibration.json')['coefficient']
    assert lam==3.565030217944086
    model,proc=policy('R0')
    named={n:p.requires_grad_() for n,p in model.named_parameters() if '.lora_' in n}
    params=list(named.values())
    optim=torch.optim.AdamW(params,lr=5e-6)
    log=[]
    ck=out/'resume.pt'
    if ck.is_file():
        state=torch.load(ck,map_location='cpu',weights_only=True)
        assert state['lock']==lock and state['arm']==arm
        for name,param in named.items():
            param.data.copy_(state['weights'][name].to(param.device))
        optim.load_state_dict(state['opt']);log=state['history'];gallery[:]=state['gallery'].numpy()
        del state
        save(out/'steps.json',log)
    reader=Reader.__new__(Reader)
    reader.proc=subprocess.Popen(['/private/AGSE_E1_20261110/legacy/env/bin/python','-Bu',str(HOME/'training/reader.py')],
        env=dict(os.environ,CUDA_VISIBLE_DEVICES=''),stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True)
    assert reader.proc.stdout.readline().strip()=='READY'
    images=table('train')
    fine=FineReadout()
    frozen=[(p,p._version) for p in model.parameters() if not p.requires_grad]+[(p,p._version) for p in fine.cup.parameters()]
    assert all(not p.requires_grad for p,_ in frozen)
    assert all('.lora_' in n for n,p in model.named_parameters() if p.requires_grad)
    try:
        for i,pair in enumerate(pairs):
            if i<len(log):continue
            step=i+1
            before=param_digest(named)
            members=pair['members']
            rows=[roster[m['index']] for m in members]
            assert [r['side'] for r in rows]==[0,1] and all(r['pair']==pair['pair'] for r in rows)
            optim.zero_grad(set_to_none=True)
            records=[];examples=[];evidence=[]
            for member,row in zip(members,rows):
                assert row['image']==member['image'] and row['side']==member['side']
                record,image,sample=sample_one(model,proc,reader,images,row,member,gallery,gold,cfg,step,traces)
                record['before_weights']=param_digest(named)
                assert record['before_weights']==before
                observed=fine.generate(model,proc,row,image,sample)
                evidence.append(observed);records.append(record);examples.append((image,sample))
            rf_norm=grad_norm([p.grad for p in params])
            saved_rf=[p.grad.detach().cpu() if p.grad is not None else None for p in params]
            rf_digest=tensor_digest(saved_rf) if step==1 else None
            optim.zero_grad(set_to_none=True)
            direction,geometry=fine.directions.measure([ev['visual'] for ev in evidence],
                [fine.targets[r['panel']][r['image']][:4] for r in rows],rows,arm)
            for r,record,example,obs,vector in zip(rows,records,examples,evidence,direction):
                image,sample=example
                record['greedy_stats']=fine.backward(model,r,image,sample,obs,vector)
                f=traces/(r['image']+'.greedy.pt');save_tensor(f,obs);record['greedy']=sha(f)
            assert param_digest(named)==before
            aux_norm=grad_norm([p.grad for p in params])
            for param,rf in zip(params,saved_rf):
                if param.grad is not None:param.grad.mul_(lam)
                if rf is not None:
                    prior=rf.to(param.device)
                    if param.grad is None:param.grad=prior
                    else:param.grad.add_(prior)
            del saved_rf
            norm=float(torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True))
            if norm>0:optim.step()
            assert all(not p.requires_grad and p.grad is None and p._version==v for p,v in frozen)
            after=param_digest(named)
            entry=dict(step=step,pair=pair['pair'],members=records,before_weights=before,after_weights=after,
                       rf_norm=rf_norm,aux_norm=aux_norm,norm=norm,coefficient=lam,geometry=geometry,rf_gradient_sha256=rf_digest)
            if arm=='pair' and step==1:
                other=read(out.parent/'rank/steps.json')[0]
                for key in ('before_weights','rf_norm','rf_gradient_sha256'):
                    assert entry[key]==other[key],key
                for here,there in zip(records,other['members']):
                    for key in ('rng','image','trajectory','projection','reward','advantage','scores','before_weights'):
                        assert there[key]==here[key],key
            log.append(entry)
            save_tensor(ck,dict(lock=lock,arm=arm,weights={n:p.detach().cpu() for n,p in named.items()},opt=optim.state_dict(),
                                history=log,gallery=torch.from_numpy(gallery)))
            save(out/'steps.json',log)
            print(arm,step,pair['pair'],'RFPO',rf_norm,'aux',aux_norm,'combined',norm,flush=True)
    finally:
        reader.close()
    assert len(log)==20
    model.save_pretrained(out/'adapter')
    save(out/'complete.json',dict(lock=lock,initial=cfg['adapter'],final=sha(out/'adapter/adapter_model.safetensors'),
        scores=sha(out/'steps.json'),steps=len(log),images=40,train=sha(inputs/'roster.json'),pairs=sha(inputs/'pairs.json'),
        updates=sum(z['norm']>0 for z in log),seed_base=231000000,batch='a',arm=arm,calibration=sha(HOME/'calibration.json'),
        gpu=torch.cuda.get_device_name(),cuda=torch.version.cuda,torch=str(torch.__version__)))


if __name__=='__main__':
    main(sys.argv[1])
