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
from guard import GATES, DetailCheck, update, snapshot, restore, rng_state, set_rng, digest_nested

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


def main(arm):
    assert G==8 and arm=='guard' and os.environ['CUBLAS_WORKSPACE_CONFIG']==':4096:8'
    setup()
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False
    cfg=seal()
    lock=sha(HOME/'training_lock.json')
    inputs=HOME/'inputs'
    roster=read(inputs/'roster.json')['rows']
    assert len(roster)==24 and roster==sorted(roster,key=lambda r:r['rgb_sha256'])
    archive={t:read(ARCHIVE/'records'/t/'complete.json') for t in PANELS}
    fb={t:read(p/'feedback_verified.json')['images'] for t,p in PANELS.items()}
    with np.load(inputs/'gallery.npz') as g:
        gallery=g['sim'].copy()
        gold=g['gold']
        assert len(gallery)==216 and gold.shape==gallery.shape and gold.any(0).all() and gold.any(1).all()
        for r in roster:
            assert g['images'][r['gallery_index']]==r['image']
    out=HOME/'models'/arm
    traces=out/'trajectories'
    traces.mkdir(parents=True,exist_ok=True)
    if (out/'complete.json').is_file():
        c=read(out/'complete.json')
        assert c['lock']==lock and c['steps']==24 and c['final']==sha(out/'adapter/adapter_model.safetensors')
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
        set_rng(state['rng'])
        del state
    reader=Reader.__new__(Reader)
    reader.proc=subprocess.Popen(['/private/AGSE_E1_20261110/legacy/env/bin/python','-Bu',str(HOME/'training/reader.py')],
           env=dict(os.environ,CUDA_VISIBLE_DEVICES=''),stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True)
    assert reader.proc.stdout.readline().strip()=='READY'
    images=table('train')
    baseline=HOME.parent/'joint_selected24_20261130'
    assert sha(inputs/'manifest.json')==sha(baseline/'inputs/manifest.json')=='ebe3e1cab2a711f81eca6f8c2d747527331774ad0b11b77a6842956b1fe1a506'
    refs={a:read(baseline/'models'/a/'steps.json') for a in ('strict','new')}
    assert not model.training
    detail=None
    try:
        for j,r in enumerate(roster):
            if j<len(log):
                continue
            seed=231000000+1000*j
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
            idx=r['gallery_index']
            # Only this group may replace one row. Build two decisions from the same entire gallery.
            original_row=gallery[idx].copy()
            strict,strict_select=decision(scored['items'],sims,gallery,gold,idx,'strict')
            gallery[idx]=original_row
            joint,joint_select=decision(scored['items'],sims,gallery,gold,idx,'new')
            gallery[idx]=original_row
            assert strict_select['strict']==joint_select['strict'] and strict_select['joint_proposal']==joint_select['joint_proposal']
            comparator=[a for a in refs if prefix_hash==refs[a][j]['before_weights']]
            for a in comparator:
                compare_raw(raw,torch.load(baseline/'models'/a/'trajectories'/(name+'.pt'),weights_only=True,map_location='cpu'))
                assert fmt.tolist()==refs[a][j]['format'] and scored['items']==refs[a][j]['scores']
            step=j+1
            gate=None
            choice='strict'
            args=(model,params,optim,history,context,fmt)
            if step in GATES and not np.array_equal(strict,joint):
                trials=out/'trials'/str(step)
                trials.mkdir(parents=True,exist_ok=True)
                pre=snapshot(named,optim)
                pre_digest=digest_nested(pre['opt'])
                pre_rng=digest_nested(pre['rng'])
                if detail is None:
                    detail=DetailCheck(roster,images,cfg)
                    set_rng(pre['rng'])
                attempts={}
                records={}
                summary={}
                for which,reward,selection in [('strict',strict,strict_select),('new',joint,joint_select)]:
                    restore(pre,named,optim)
                    assert prefix_hash==param_digest(named) and pre_digest==digest_nested(optim.state_dict()) and pre_rng==digest_nested(rng_state())
                    val=update(*args,reward)
                    state=snapshot(named,optim)
                    h=param_digest(named)
                    for a in comparator:
                        if all(x['after_weights']==y['after_weights'] for x,y in zip(log,refs[a])) and refs[a][j]['advantage']==val.advantage.tolist():
                            assert refs[a][j]['norm']==val.norm and refs[a][j]['after_weights']==h,(step,a,which)
                    save_tensor(trials/(which+'_state.pt'),dict(**state,selected_row=torch.from_numpy(sims[selection['winner']].copy())))
                    data=detail.run(model,proc)
                    record_file=trials/(which+'_greedy.pt')
                    save_tensor(record_file,dict(weights=h,query=QUERY,template=cfg['template'],rows=data))
                    summary[which]=dict(weights=h,optimizer=digest_nested(state['opt']),rng=digest_nested(state['rng']),
                        reward=reward.tolist(),advantage=val.advantage.tolist(),norm=val.norm,winner=selection['winner'],
                        greedy_sha=sha(record_file),state_sha=sha(trials/(which+'_state.pt')),
                        correct=[b for x in data for b in x['correct']])
                    attempts[which]=(state,val)
                lost=[i for i,(s,n) in enumerate(zip(summary['strict']['correct'],summary['new']['correct'])) if s and not n]
                gained=[i for i,(s,n) in enumerate(zip(summary['strict']['correct'],summary['new']['correct'])) if n and not s]
                choice='strict' if lost else 'new'
                state,val=attempts[choice]
                restore(state,named,optim)
                assert param_digest(named)==summary[choice]['weights'] and digest_nested(optim.state_dict())==summary[choice]['optimizer']
                assert digest_nested(rng_state())==summary[choice]['rng']
                gate=dict(step=step,pre_weights=prefix_hash,pre_optimizer=pre_digest,pre_rng=pre_rng,
                    trials=summary,lost=lost,gained=gained,selected=choice)
                save(trials/'decision.json',gate)
                del attempts,state,pre,data
            else:
                val=update(*args,strict)
            rewards,select=(joint,joint_select) if choice=='new' else (strict,strict_select)
            gallery[idx]=sims[select['winner']]
            total,adv,norm,errors=val
            post=param_digest(named)
            matching=[a for a in comparator if all(x['after_weights']==y['after_weights'] for x,y in zip(log,refs[a])) and refs[a][j]['advantage']==adv.tolist()]
            for a in matching:
                assert refs[a][j]['norm']==norm and refs[a][j]['after_weights']==post
            file=traces/(name+'.pt')
            save_tensor(file,raw)
            # Store the raw visible-gallery projections needed to reproduce every choice.
            simfile=traces/(name+'.npy')
            with simfile.open('wb') as f:
                np.save(f,sims)
            log.append(dict(step=j+1,image=name,rgb=r['rgb_sha256'],rng=seed,query=QUERY,format=fmt.tolist(),
                scores=scored['items'],**select,reward=rewards.tolist(),total=total.tolist(),advantage=adv.tolist(),
                norm=norm,replay_tokens=len(errors),replay_max_error=max(errors,default=0.),
                before_weights=prefix_hash,after_weights=post,
                trajectory=sha(file),projection=sha(simfile),matched_trajectory_verified=comparator, matched_update_verified=matching, submitted=choice,
                gate=sha(out/'trials'/str(step)/'decision.json') if gate else None,
                tool_paths=sum(len(a)>1 for a in raw['actions'])))
            save_tensor(ck,dict(lock=lock,arm=arm,weights={n:p.detach().cpu() for n,p in named.items()},
                opt=optim.state_dict(),rng=rng_state(),history=log,gallery=torch.from_numpy(gallery)))
            save(out/'steps.json',log)
            print(arm,j+1,name,'strict',select['strict_slot'],'winner',select['winner'],'gradient',norm,flush=True)
    finally:
        reader.close()
    assert [z['image'] for z in log]==[r['image'] for r in roster]
    model.save_pretrained(out/'adapter')
    end=sha(out/'adapter/adapter_model.safetensors')
    endpoints=[a for a in refs if read(baseline/'models'/a/'complete.json')['final']==end]
    if all(z['reward']==z['strict'] for z in log):
        assert 'strict' in endpoints
    if all(z['reward']==ref['reward'] and z['winner']==ref['winner'] for z,ref in zip(log,refs['new'])):
        assert 'new' in endpoints
    save(out/'complete.json',dict(endpoints=endpoints,trial_steps=[z['step'] for z in log if z['gate']],
         accepted=[z['step'] for z in log if z['submitted']=='new'],lock=lock,initial=cfg['adapter'],final=sha(out/'adapter/adapter_model.safetensors'),
         scores=sha(out/'steps.json'),steps=len(log),train=sha(inputs/'roster.json'),updates=sum(z['norm']>0 for z in log),
         gpu=torch.cuda.get_device_name(),cuda=torch.version.cuda,torch=str(torch.__version__)))


if __name__=='__main__':
    main(sys.argv[1])
