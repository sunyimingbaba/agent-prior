"""Protect contrastive caption score differences while estimating an image-to-text bias."""
import json
import sys

import numpy as np
import torch

from fit import basis, groups, n, d, ROOT, store

ALPHAS=(0.,.25,.5,1.)
ARMS=('baseline','rank','joint')


def remove_axes(ref, examples):
    """An SVD projection removes span of all training fine-detail phrase differences."""
    axes=(examples[:,::2]-examples[:,1::2]).reshape(-1,examples.shape[-1])
    _,sigma,vt=np.linalg.svd(axes,full_matrices=False)
    selected=vt[sigma>sigma[0]*1e-10]
    image=ref-(ref@selected.T)@selected
    np.testing.assert_allclose(image@axes.T,0.,atol=1e-10,rtol=0)
    return image


def measures(visual, captions, owners, detail, detail_rows, data, image_reference, alpha):
    statistics,answer=d.directional(visual,captions,owners,detail,detail_rows,data,.25)
    if alpha:
        correction=alpha*n.mean_topk(captions@image_reference.T)
        ranks=n.ref.recalls(visual@captions.T-correction[None,:],np.arange(len(visual))[:,None]==owners)
        for k in n.RECALL:
            statistics[f'I2T_R{k}']=ranks[k]
        flat=detail.reshape(-1,768)
        bias=alpha*n.mean_topk(flat@image_reference.T).reshape(detail.shape[:2])
        scores=np.einsum('ijd,id->ij',detail,visual[detail_rows])-bias
        answer=scores[:,::2]>scores[:,1::2]
        statistics['mR']=np.stack([v for k,v in statistics.items() if k!='mR']).mean(0)
    return statistics,answer


def fit(data):
    _,ix,folds=groups(data)
    reference=data['vref']
    visual,captions,owners,detail=data['visual'],data['captions'],data['owners'],data['detail']
    selected=data['indices']
    rank,joint={},{}
    for a in ALPHAS:
        q,b=measures(visual,captions,owners,detail,selected,data,reference,a)
        rank[a]=dict(mR=float(q['mR'][selected].mean()),AB=int(b.sum()),both=int(b[ix].all(1).sum()))
        occurrence=np.empty(40)
        observed=np.zeros_like(b)
        for group in folds:
            keep=np.delete(ix,group,axis=0).ravel()
            unseen=ix[group].ravel()
            mod=remove_axes(reference,detail[keep])
            q,b=measures(visual,captions,owners,detail,selected,data,mod,a)
            occurrence[unseen]=q['mR'][selected[unseen]]
            observed[unseen]=b[unseen]
        joint[a]=dict(mR=float(occurrence.mean()),AB=int(observed.sum()),both=int(observed[ix].all(1).sum()))
    alpha=max(rank,key=lambda a:(round(rank[a]['mR'],12),-a))
    pass_gate=(alpha>0 and joint[alpha]['mR']>rank[0.]['mR']+1e-12 and
               all(joint[alpha][k]>=rank[0.][k] for k in ('AB','both')))
    return dict(rank=rank,joint=joint,chosen=float(alpha),pass_gate=pass_gate,inputs=data['proof'],
                code=n.sha(ROOT/'code/protected_calibration.py'),protocol=n.sha(ROOT/'文本偏置的细节保护口径.md'))


def evaluate_gallery(data, alpha, stage):
    if stage=='holdout':
        rows=n.ref.load_rows()
        native,cols,hard=n.ref.text_bank(rows)
        n.ref.ROOT=n.ARCHIVE
        archive={'a':n.ref.features('strict',rows)[0]}
        fine=rows
        caption_vec=native[cols.flatten()].double().numpy()
        indexes=np.arange(200)
        detail=hard.double().numpy()
    else:
        panels,locked=n.shared.score_formal.checked_rows()
        ids,cols,native,hard=locked
        rows,fine=panels['official'],panels['first106']
        indexes=np.array([ids[r['rgb_sha256']] for r in fine])
        detail=np.stack([hard['hard'][[i for k in 'DE' for i in hard['maps']['primary'][r['image']][k]]]
                        .double().numpy() for r in fine])
        caption_vec=native['native'][cols.flatten()].double().numpy()
        archive={}
        for seed in 'abc':
            location=n.ARCHIVE if seed=='a' else n.ARCHIVE/'replication'/seed
            p=location/'formal/outputs/strict/features.pt'
            assert n.sha(p)==n.read(p.parent/'complete.json')['features']
            blob=torch.load(p,weights_only=True,map_location='cpu')
            assert blob['images']==[r['image'] for r in rows]
            archive[seed]=blob['features']
    standard=data['vref']
    protect=remove_axes(standard,data['detail'])
    raw=alpha*n.mean_topk(data['detail'].reshape(-1,768)@protect.T).reshape(data['detail'].shape[:2])
    np.testing.assert_allclose(raw[:,::2],raw[:,1::2],atol=1e-12,rtol=0)
    evaluated={}
    for key,features in archive.items():
        v=features.double().numpy()
        evaluated[key]={arm:measures(v,caption_vec,np.arange(len(v)).repeat(5),detail,indexes,data,
             protect if arm=='joint' else standard,0. if arm=='baseline' else alpha) for arm in ARMS}
    if stage=='official':
        evaluated['mean']={arm:({k:np.stack([evaluated[seed][arm][0][k] for seed in 'abc']).mean(0) for k in
                                 evaluated['a'][arm][0]},
                                 np.stack([evaluated[seed][arm][1] for seed in 'abc']).mean(0)) for arm in ARMS}
    table={}
    for key,arms in evaluated.items():
        if stage=='holdout':
            prepared={}
            for arm,(m,c) in arms.items():
                m.update({k:c[:,i].astype(float) for i,k in enumerate('DEFG')})
                m.update(DE=c[:,:2].mean(1),FG=c[:,2:].mean(1))
                prepared[arm]=m
            n.ref.CONTRASTS=[('rank','baseline'),('joint','baseline'),('joint','rank')]
            table[key]=n.ref.compare(rows,prepared)
        else:
            table[key]=dict(levels={},contrasts={})
            for arm,(m,b) in arms.items():
                table[key]['levels'][arm]=dict(**{k:float(x.mean()) for k,x in m.items()},DE=float(b.mean()),
                                                correct=float(b.sum()))
            for a,b in [('rank','baseline'),('joint','baseline'),('joint','rank')]:
                va,vc=arms[a];vb,vd=arms[b]
                comp=n.shared.score_formal.estimates({k:v-vb[k] for k,v in va.items()},[r['image'] for r in rows])
                comp.update(n.shared.score_formal.estimates({'DE':vc.astype(float).mean(1)-vd.astype(float).mean(1)},
                                                            [r['pair'] for r in fine]))
                table[key]['contrasts'][a+'-'+b]=comp
    return table


if __name__=='__main__':
    stage=sys.argv[1]
    torch.set_num_threads(2)
    data=basis()
    if stage=='fit':
        model=fit(data)
        store('文本偏置训练核验.json',model)
        print(model)
    else:
        model=n.read(ROOT/'文本偏置训练核验.json')
        assert model['pass_gate'] and model['code']==n.sha(ROOT/'code/protected_calibration.py')
        if stage=='official':
            gate=n.read(ROOT/'文本偏置留出.json')['a']['contrasts']['joint-baseline']
            assert gate['mR']['mean']>1e-12 and gate['DE']['mean']>=-1e-12
        results=evaluate_gallery(data,model['chosen'],stage)
        store('文本偏置'+('留出' if stage=='holdout' else '正式')+'.json',results)
        for k,r in results.items():
            print(k,r['contrasts']['joint-baseline']['mR'],r['contrasts']['joint-baseline']['DE'])
