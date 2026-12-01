"""Fit both locked gates on all 40 strict-A training cases without opening prediction data."""
import json
from pathlib import Path
import sys

import numpy as np
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from crossfit_centroids import BASE, STAGE, read, sha, load, predict, base


def main():
    torch.set_num_threads(1)
    check=read(HERE.parent/'result.json')
    assert check['passed'] and sha(HERE.parent/'crossfit_centroids.py')==check['inputs']['script']
    gal=BASE/'greedy_joint_rank40/inputs'
    record=BASE/'strict_full40_action_20261201/records'
    archived=read(record/'complete.json')
    assert sha(record/'complete.json')==check['inputs']['paired_paths'] and sha(record/'visuals.pt')==archived['visuals']
    initial=STAGE/'evidence/start/greedy.pt'
    assert sha(initial)==check['inputs']['greedy']
    fit=load(initial)
    assert len(fit)==40 and all(v['actions']==[[151645]] and not v['calls'] for v in fit)
    hidden=torch.stack([r['hidden'] for r in fit]).double().numpy()
    paired=load(record/'visuals.pt')
    assert torch.equal(paired['direct'],torch.stack([r['visual'] for r in fit]))
    roster=read(gal/'roster.json')['rows']
    assert sha(gal/'roster.json')==check['inputs']['training']
    names=[r['image'] for r in roster]
    assert names==paired['images']==[r['image'] for r in fit] and len(set(names))==40
    assert all(r['split']=='train' and r['rgb_sha256']==v['rgb'] for r,v in zip(roster,fit))
    ids=np.array(paired['gallery_indices']);assert ids.tolist()==[r['gallery_index'] for r in roster]
    occ=BASE/'strict_full40_owner_20261201/inputs/visible_occurrences.json'
    assert sha(occ)==check['inputs']['occurrences']
    note=read(occ)
    assert sha(gal/'gallery.npz')==note['gallery']
    native=BASE/'relation_candidates_20261120/native/features.pt'
    assert sha(native)=='5c0dcbba85f01c5a60ee68d0bbcd61911e49d2d575c3645e6b9c432eedc2af63'
    with np.load(gal/'gallery.npz') as g:
        fixed=g['sim'].astype(float)
        texts=load(native)['features'][g['visible_ids']].double()
    owners,columns=np.array(note['owners']),np.array(note['columns'])
    gold=np.arange(216)[:,None]==owners[None,:]
    assert gold.shape==(216,656)
    targets={}
    for panel,where in [('98','joint_answer_pairs_20261127/fresh98'),('118','hard_reward_calibration_20261127/followup_pool')]:
        folder=BASE/where/'inputs';assert sha(folder/'vectors.pt')==read(folder/'manifest.json')['compiled']['vectors.pt']
        targets[panel]=load(folder/'vectors.pt')
    hard=torch.stack([targets[r['panel']][r['image']][:4] for r in roster]).double()
    sig=np.stack([(paired[k].double()@texts.T).numpy() for k in ('direct','tool')])
    ab=np.stack([((paired[k].double()[:,None]*(hard[:,::2]-hard[:,1::2])).sum(-1)>0).numpy() for k in ('direct','tool')])
    gain_ab=(ab[1].astype(int)-ab[0].astype(int)).sum(1)
    fixed[ids]=sig[0]
    def mr():
        return np.mean([x.mean() for x in base.evaluate(fixed[:,columns],gold).values()])
    start=mr();assert abs(start-check['levels']['strict']['mR'])<1e-12
    gain_mr=[]
    for i,j in enumerate(ids):
        fixed[j]=sig[1,i];gain_mr.append(mr()-start);fixed[j]=sig[0,i]
    gain_mr=np.asarray(gain_mr)
    labels=dict(rank=gain_mr>1e-12,joint=(gain_mr>=-1e-12)&(gain_ab>=0)&((gain_mr>1e-12)|(gain_ab>0)))
    mean=hidden.mean(0);x=hidden-mean;x/=np.linalg.norm(x,axis=1,keepdims=True)
    state={'mean':torch.from_numpy(mean)}
    for k,y in labels.items():
        assert 0<y.sum()<40
        pos=x[y].mean(0);neg=x[~y].mean(0);pos/=np.linalg.norm(pos);neg/=np.linalg.norm(neg)
        state[k]=dict(positive=torch.from_numpy(pos),negative=torch.from_numpy(neg),direction=torch.from_numpy(pos-neg),positive_count=int(y.sum()))
        independent=predict(hidden,np.arange(40),np.arange(40),y)[0]
        np.testing.assert_allclose((hidden-mean)@state[k]['direction'].numpy(),independent,rtol=0,atol=1e-12)
    tensor=HERE/'frozen.pt'
    if tensor.exists():
        old=load(tensor)
        assert torch.equal(old['mean'],state['mean'])
        for k in labels:
            assert old[k]['positive_count']==state[k]['positive_count']
            assert all(torch.equal(old[k][t],state[k][t]) for t in ('direction','positive','negative'))
    else:
        tmp=tensor.with_suffix('.part');torch.save(state,tmp);tmp.replace(tensor)
    adapter=BASE/'joint_extended40_20261130/models/strict/adapter/adapter_model.safetensors'
    digest=sha(adapter);assert digest=='9a9fbe8faf472d0091b14da48357daeebde07409a810b427eddf092a992fb266'
    out=dict(adapter=digest,tensors=sha(tensor),format='CPU float64 3584-vectors',rule='(hidden.double().cpu()-mean) dot direction > 0',
        question='Describe the visible features of this remote sensing image.',protocol=sha(HERE/'事前协议.md'),
        fit_script=sha(Path(__file__)),crossfit=sha(HERE.parent/'result.json'),gallery=sha(gal/'gallery.npz'),
        occurrences=sha(occ),native_text_features=sha(native),actual_greedy=sha(initial),two_paths=sha(record/'complete.json'),
        roster=sha(gal/'roster.json'),counts={k:int(y.sum()) for k,y in labels.items()},sources=[
           dict(image=r['image'],rgb=r['rgb_sha256'],pair=r['pair'],delta_mR=float(gain_mr[i]),delta_AB=int(gain_ab[i]),
                rank=bool(labels['rank'][i]),joint=bool(labels['joint'][i])) for i,r in enumerate(roster)])
    path=HERE/'frozen.json'
    if path.exists():assert read(path)==out
    else:
        tmp=path.with_suffix('.part');tmp.write_text(json.dumps(out,ensure_ascii=False,indent=2,allow_nan=False)+'\n');tmp.replace(path)
    print(out['counts'],sha(tensor),sha(path))


if __name__=='__main__':
    main()
