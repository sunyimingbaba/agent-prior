"""Independent native CUP checks, gallery reconstruction and finite differences for both images."""
import argparse
from pathlib import Path
import hashlib
import sys
import time
import json
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT.parent
LEGACY=BASE/"greedy_joint_rank40/training_audit"
sys.path.insert(0,str(LEGACY))
from native_directions import cutoff, sigmoid
import importlib.util
spec=importlib.util.spec_from_file_location("independent_original",LEGACY/"verify.py")
old=importlib.util.module_from_spec(spec)
spec.loader.exec_module(old)
read=old.read
sha=old.sha


def directions(x, hard, matrix, gold, texts, indices, fixed_abs=None):
    x=x/np.linalg.norm(x,axis=1,keepdims=True)
    m=matrix.copy()
    m[indices]=x @ texts.T
    i2t,gi=cutoff(m,gold); t2i,gt=cutoff(m.T,gold.T)
    rg=(gi[indices]+gt.T[indices])@texts/2
    raw=hard[:,:,0]-hard[:,:,1]
    mar=np.einsum('bnf,bf->bn',raw,x)
    sep=mar.mean(axis=0);bias=(mar[0]-mar[1])/2
    stop=np.abs(bias) if fixed_abs is None else fixed_abs
    scaled=(stop-sep)/.02
    weights=-sigmoid(scaled)/(.02*4)
    dg=np.einsum('n,bnf->bf',weights,raw)
    def tangent(g):
        y=-(g-x*np.sum(g*x,axis=1,keepdims=True))
        n=np.linalg.norm(y)
        return y/n if n>0 else y,n
    r,nr=tangent(rg);d,nd=tangent(dg)
    both=r+d
    joint=both/np.linalg.norm(both) if np.linalg.norm(both)>1e-12 else r
    return dict(i2t=i2t,t2i=t2i,rank_loss=(i2t+t2i)/2,pair_loss=np.logaddexp(0,scaled).mean(), separation=sep,
                margins=mar,bias=bias,rg=rg,dg=dg,r=r,d=d,pair=joint,nr=nr,nd=nd)


def audit_reward(reader,row,member,gallery,gold,visible,hidden,hard,folder,expected_seed):
    p=folder/(row['image']+'.pt');sim_path=folder/(row['image']+'.npy')
    assert sha(p)==member['trajectory'] and sha(sim_path)==member['projection']
    raw=torch.load(p,map_location='cpu',weights_only=True)
    assert raw['rng']==member['rng']==expected_seed and raw['query']==member['query'] and raw['feedback']==row['feedback']
    scored,sims=old.project(reader,row,raw['terminal_hidden'],hard,visible,hidden)
    assert scored==member['scores']
    np.testing.assert_array_equal(sims,np.load(sim_path))
    r2,strict,ab=old.rewards(scored)
    np.testing.assert_array_equal(r2,member['retrieval']);np.testing.assert_array_equal(strict,member['strict'])
    leader=int(strict.argmax());index=row['gallery_index']
    allowed=[leader] if leader!=r2.argmax() else [s for s in range(8) if np.all(ab[s]>=ab[leader])]
    assert member['allowed']==allowed and member['strict_slot']==leader
    gallery[index]=sims[leader];before=old.averages(gallery,gold)
    acceptable={leader:before}
    for slot in allowed:
        gallery[index]=sims[slot];v=old.averages(gallery,gold)
        np.testing.assert_allclose(v,member['alternatives'][str(slot)],atol=1e-13,rtol=0)
        if v[0]>before[0]+1e-12 and np.all(v[1:]>=before[1:]-1e-12):
            acceptable[slot]=v
    best=max(x[0] for x in acceptable.values())
    winner=min(k for k,v in acceptable.items() if v[0]>=best-1e-12) if best>before[0]+1e-12 else leader
    assert winner==member['winner']
    gallery[index]=sims[winner]
    np.testing.assert_allclose(before,member['visible_before'],atol=1e-13,rtol=0)
    np.testing.assert_allclose(old.averages(gallery,gold),member['visible_after'],atol=1e-13,rtol=0)
    reward=strict.copy();reward[[leader,winner]]=reward[[winner,leader]]
    from agent.grpo.reward import r_format
    fmt=np.array([r_format(path[0]['text']) for path in raw['actions']])
    total=reward+fmt;adv=(total-total.mean())/(total.std(ddof=1)+1e-8)
    for field,expected in [('reward',reward),('format',fmt),('total',total),('advantage',adv)]:
        np.testing.assert_array_equal(expected,member[field])
    greedy_path=folder/(row['image']+'.greedy.pt')
    assert sha(greedy_path)==member['greedy']
    ev=torch.load(greedy_path,map_location='cpu',weights_only=True)
    assert ev['image']==row['image'] and ev['rgb']==row['rgb_sha256']
    assert torch.equal(ev['tokens_before_terminal'],torch.tensor([ev['prefix_ids'][-1][0]+ev['actions'][-1][:-1]]))
    rel=float((ev['hidden']-ev['replay']).norm()/ev['hidden'].norm())
    assert abs(rel-member['greedy_stats']['relative_hidden_error'])<1e-6
    return ev


def main(arm):
    assert torch.get_num_threads()==4
    inputs=ROOT/'inputs';roster=read(inputs/'roster.json')['rows'];pairs=read(inputs/'pairs.json')
    manifest=read(inputs/'manifest.json')
    assert all(sha(inputs/k)==v for k,v in manifest['files'].items())
    old.pool_reader.SCORING=old.PANELS['98'];reader=old.pool_reader.Reader()
    with np.load(inputs/'gallery.npz') as g:
        initial=g['sim'];gallery=initial.copy();gold=g['gold'];visible=g['visible_ids'];hidden=g['hidden_mask']
    texts=reader.features.numpy()[visible]
    targets={}
    for tag,folder in old.PANELS.items():
        path=folder/'inputs/vectors.pt';assert sha(path)==read(folder/'inputs/manifest.json')['compiled']['vectors.pt']
        tensors=torch.load(path,weights_only=True,map_location='cpu')
        targets.update({row['image']:tensors[row['image']][:4].double() for row in roster if row['panel']==tag})
    out=ROOT/'batches/a/models'/arm;traces=out/'trajectories'
    results=[];last=None
    for j,pair in enumerate(pairs):
        while not (out/'steps.json').exists() or len(read(out/'steps.json'))<=j:time.sleep(3)
        step=read(out/'steps.json')[j];assert step['pair']==pair['pair'] and step['step']==j+1
        if last is not None:assert last==step['before_weights']
        last=step['after_weights']
        rows=[roster[m['index']] for m in pair['members']]
        assert all(row['side']==i for i,row in enumerate(rows))
        assert all(rows[0][k]==rows[1][k][::-1] for k in ('A','B'))
        hs=np.stack([targets[row['image']].numpy().reshape(2,2,-1) for row in rows])
        np.testing.assert_array_equal(hs[0],hs[1][:,::-1])
        ev=[]
        for row,member,order in zip(rows,step['members'],pair['members']):
            assert member['before_weights']==step['before_weights'] and all(member[k]==v for k,v in order.items())
            ev.append(audit_reward(reader,row,member,gallery,gold,visible,hidden,targets[row['image']],traces,231000000+1000*order['index']))
        x=np.stack([v['visual'].double().numpy() for v in ev])
        indices=[row['gallery_index'] for row in rows]
        calc=directions(x,hs,initial,gold,texts,indices);geo=step['geometry']
        for k,y in [('rank_loss','rank_loss'),('rank_i2t','i2t'),('rank_t2i','t2i'),('margins','margins'),
                    ('separation','separation'),('bias','bias'),('pair_loss','pair_loss'),
                    ('ranking_tangent_norm','nr'),('detail_tangent_norm','nd')]:
            np.testing.assert_allclose(geo[k],calc[y],atol=1e-12,rtol=1e-9)
        assert np.max(np.abs(calc['dg'][0]+calc['dg'][1]))<1e-13
        chosen=calc['pair'] if arm=='pair' else calc['r']
        real=np.stack([v['descent'].double().numpy() for v in ev])
        np.testing.assert_allclose(real,chosen,atol=1e-10,rtol=1e-9)
        np.testing.assert_allclose(np.linalg.norm(real,axis=1),geo['component_norms'],atol=1e-12)
        detail=dict(step=j+1,pair=pair['pair'],max_direction_error=float(np.max(np.abs(real-chosen))),native_max_errors=[],
                    exact_hidden_replay=sum(torch.equal(v['hidden'],v['replay']) for v in ev),
                    tool_calls=sum(len(v['calls']) for v in ev),
                    first_token_eos=sum(v['actions'] in ([[151645]],[[151643]]) for v in ev))
        endpoints=j in (0,19)
        if endpoints:detail['native_hidden_derivatives']=[]
        for row,v,component in zip(rows,ev,real):
            pix=reader.native.preprocess(reader.rgb(reader.images,row))[None]
            def embed(h):
                with torch.no_grad():
                    return reader.native.img_embeds(pix,agent_hidden=h[None])['image_feats'][0].double().numpy()
            u=v['hidden'].float();actual=embed(u)
            np.testing.assert_allclose(actual,v['visual'].double().numpy(),atol=1e-5,rtol=1e-5)
            detail['native_max_errors'].append(float(np.max(np.abs(actual-v['visual'].double().numpy()))))
            if endpoints:
                g=v['hidden_gradient'].float(); n=float(g.norm());assert n>0
                du=g/n; eps=.05
                fd=float(-(embed(u+eps*du)-embed(u-eps*du))@component/(2*eps))
                assert abs(fd-n)<max(.00004,.04*n),(fd,n,row['image'])
                detail['native_hidden_derivatives'].append(dict(finite_difference=fd,autograd=n))
        if endpoints:
            # Freeze the center at its value at the unperturbed point throughout both differences.
            q=x/np.linalg.norm(x,axis=1,keepdims=True);eps=1e-7
            plus=directions(q+eps*real,hs,initial,gold,texts,indices,np.abs(calc['bias']))
            minus=directions(q-eps*real,hs,initial,gold,texts,indices,np.abs(calc['bias']))
            for target,g in [('rank_loss','rg'),('pair_loss','dg')]:
                fd=(plus[target]-minus[target])/(2*eps);reference=(calc[g]*real).sum()
                assert abs(fd-reference)<max(2e-7,.01*abs(reference)),(fd,reference,target)
                detail[target+'_directional_fd']=float(fd);detail[target+'_directional_analytic']=float(reference)
        results.append(detail);print(arm,j+1,flush=True)
    while not (out/'complete.json').is_file():time.sleep(2)
    complete=read(out/'complete.json'); log=read(out/'steps.json')
    assert complete['lock']==sha(ROOT/'training_lock.json') and complete['pairs']==sha(inputs/'pairs.json')
    assert complete['train']==sha(inputs/'roster.json') and complete['scores']==sha(out/'steps.json')
    assert complete['steps']==len(log)==20 and complete['images']==40 and complete['updates']==sum(s['norm']>0 for s in log)
    assert complete['final']==sha(out/'adapter/adapter_model.safetensors') and complete['calibration']==sha(ROOT/'calibration.json')
    archive={str(f.relative_to(ROOT)):dict(bytes=f.stat().st_size,sha256=sha(f)) for f in sorted(out.rglob('*')) if f.is_file()}
    audit=dict(arm=arm,batch='a',implementation={str(f):sha(f) for f in [Path(__file__),LEGACY/'native_directions.py',LEGACY/'verify.py']},
               final=complete['final'],optimizer_steps=complete['updates'],groups=results,archive=archive)
    (ROOT/'batches/a'/(arm+'_audit.json')).write_text(json.dumps(audit,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    main(sys.argv[1])
