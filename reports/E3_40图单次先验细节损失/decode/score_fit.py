"""Measure the final 40-image greedy A/B fit in each matched policy and training draw."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch


ROOT=Path(__file__).resolve().parents[1]
REPORTS=ROOT.parent
PREVIOUS=REPORTS/'E3_原24图扩至40图同起点_20261130'
PANELS={
    '98':REPORTS/'E3_双收益回答对的偏好训练_20261127/validation98/fresh98/inputs',
    '118':REPORTS/'E3_困难奖励跨图跨措辞校准_20261127/followup_pool/inputs',
}
VECTORS={
    '98':'9d0024f2f1b47f8a3e42c109173ffc9e6ec2c92af5136f49e23fc8de9624ef31',
    '118':'b51bfc774a6fff34a628d38e8a97444baf606049ac2d64750e5dadb51293e953',
}
TAU=.02

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_bytes())
def save(p,data):
    p.parent.mkdir(parents=True,exist_ok=True)
    raw=(json.dumps(data,indent=2,ensure_ascii=False,allow_nan=False)+'\n').encode()
    if p.exists():assert p.read_bytes()==raw,p
    else:
        t=p.with_suffix('.part');t.write_bytes(raw);t.replace(p)

def load_rows():
    f=PREVIOUS/'inputs/roster.json'
    assert sha(f)=='6cf8949caf0755c02096bc6fb2bcbab21ae6ae83ec1ffc5bf19d81947120c4f5'
    rows=read(f)['rows']
    hard={}
    for panel,folder in PANELS.items():
        lock=read(folder/'manifest.json')['compiled']
        assert sha(folder/'rows.json')==lock['rows.json']
        assert sha(folder/'vectors.pt')==lock['vectors.pt']==VECTORS[panel]
        all_rows={r['image']:r for r in read(folder/'rows.json')}
        vectors=torch.load(folder/'vectors.pt',weights_only=True,map_location='cpu')
        for r in rows:
            if str(r['panel'])==panel:
                name=r['image'];base=all_rows[name]
                assert all(r[k]==base[k] for k in ('image','rgb_sha256','A','B','pair','side'))
                hard[name]=vectors[name][:4].double()
    assert len(rows)==len(hard)==40 and len({r['pair'] for r in rows})==20
    return rows,hard

def per(batch, tag, rows, hard):
    d=ROOT/'batch'/batch/'fit/outputs'/tag
    p=d/'features.pt'
    idx,cp=read(d/'archive_index.json'),read(d/'complete.json')
    assert idx['completion']==sha(d/'complete.json') and sha(p)==idx['features']==cp['features']
    blob=torch.load(p,weights_only=True,map_location='cpu')
    assert blob['images']==[r['image'] for r in rows] and blob['adapter']==idx['adapter']
    features=blob['features'].double()
    assert tuple(features.shape)==(40,768)
    rec=[]
    for r,v in zip(rows,features):
        text=hard[r['image']]
        scores=text@v; delta=(scores[::2]-scores[1::2]).numpy()
        # Independent CPU check in text-difference space with scalar products.
        axes=text[::2]-text[1::2]
        alternative=np.array([sum(t*y for t,y in zip(axis.tolist(),v.tolist())) for axis in axes])
        np.testing.assert_allclose(alternative,delta,rtol=0,atol=1e-12)
        losses=np.logaddexp(0,-delta/TAU)
        altloss=torch.nn.functional.softplus(-(axes@v)/TAU).numpy()
        np.testing.assert_allclose(altloss,losses,rtol=0,atol=1e-10)
        rec.append(dict(image=r['image'],rgb=r['rgb_sha256'],pair=r['pair'],margins=delta.tolist(),
                        correct=(delta>0).tolist(),losses=losses.tolist()))
    margin=np.array([x['margins'] for x in rec]);loss=np.array([x['losses'] for x in rec])
    save(d/'ab_fit.json',dict(adapter=blob['adapter'],feature=sha(p),temperature=TAU,questions=80,per_image=rec,
                             success=int((margin>0).sum()),mean_margin=float(margin.mean()),mean_loss=float(loss.mean()),
                             vec_sha256=VECTORS))

def summary(rows):
    results={}
    measures={}
    for b in 'abc':
        measures[b]={}
        for tag in ['margin','new_baseline']:
            artifact=read(ROOT/'batch'/b/'fit/outputs'/tag/'ab_fit.json')
            assert [r['image'] for r in artifact['per_image']]==[r['image'] for r in rows]
            measures[b][tag]=np.array([r['margins'] for r in artifact['per_image']])
        m,base=measures[b]['margin'],measures[b]['new_baseline']
        results[b]=dict(baseline_success=int((base>0).sum()), margin_success=int((m>0).sum()),
                        flips_up=int(((m>0)&(base<=0)).sum()),flips_down=int(((m<=0)&(base>0)).sum()),
                        mean_margin_change=float((m-base).mean()),
                        baseline_loss=np.logaddexp(0,-base/TAU).mean().item(),
                        margin_loss=np.logaddexp(0,-m/TAU).mean().item())
    order=list(dict.fromkeys(r['pair'] for r in rows))
    bypair=np.array([[i for i,r in enumerate(rows) if r['pair']==p] for p in order])
    losses=[];margins=[];correct=[]
    for z in measures.values():
        a,b=z['margin'],z['new_baseline']
        losses.append(np.logaddexp(0,-a/TAU)-np.logaddexp(0,-b/TAU))
        margins.append(a-b);correct.append((a>0).astype(float)-(b>0))
    draws=np.random.default_rng(20261125).integers(20,size=(20000,20))
    pooled={}
    for name,arr in [('loss',losses),('margin',margins),('accuracy',correct)]:
        multi=np.mean(arr,axis=0)
        group=multi[bypair].mean(axis=(1,2));boot=group[draws].mean(axis=1)
        pooled[name]=dict(mean=float(multi.mean()),ci=np.quantile(boot,[.025,.975]).tolist())
    save(ROOT/'evaluation/train_fit.json',dict(batches=results,pooled=pooled,temperature=TAU,
          bootstrap_draws=20000,bootstrap_seed=20261125,images=40,questions=80,pairs=20,scorer=sha(Path(__file__))))

if __name__=='__main__':
    torch.set_num_threads(1)
    rows,hard=load_rows()
    if len(sys.argv)>1:per(sys.argv[1],sys.argv[2],rows,hard)
    else:summary(rows)
