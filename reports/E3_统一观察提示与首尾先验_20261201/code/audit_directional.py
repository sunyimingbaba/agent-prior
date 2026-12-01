"""Independently verify rank probabilities and invariance for all formal predictions."""
from pathlib import Path

import numpy as np
import torch

import directional as d
import normalize as n


def expected_recall(matrix, owners):
    """Each caption has exactly one annotated image. Ties are uniformly random."""
    scores=matrix[owners,np.arange(len(owners))]
    better=(matrix>scores).sum(0)
    ties=(matrix==scores).sum(0)
    return {k:np.clip((k-better)/ties,0,1).reshape(-1,5).mean(1) for k in n.RECALL}


def reference_top_mean(sim):
    return np.array([sum(sorted(row)[-10:])/10 for row in sim])


def main():
    torch.set_num_threads(1)
    cfg=n.read(n.ROOT/'文找图训练选择.json')
    results=n.read(n.ROOT/'文找图正式.json')
    original=n.ref.CANONICAL/'features.pt'
    reference=n.frozen_basis(torch.load(original,weights_only=True,map_location='cpu')['features'].double().numpy())
    assert cfg['inputs']==reference['proof']
    rows,assets=n.shared.score_formal.checked_rows()
    idx,cols,native,hard=assets
    official,fine=rows['official'],rows['first106']
    captions=native['native'][cols.flatten()].double().numpy()
    owners=np.arange(210).repeat(5)
    clear=np.array([idx[r['rgb_sha256']] for r in fine])
    hard_indices=[[i for k in 'DE' for i in hard['maps']['primary'][r['image']][k]] for r in fine]
    detail=hard['hard'][hard_indices].double().numpy()
    trials={}
    for seed in ('a','b','c'):
        stage=n.ARCHIVE if seed=='a' else n.ARCHIVE/'replication'/seed
        for arm in ('strict','new'):
            p=stage/'formal/outputs'/arm/'features.pt'
            assert n.sha(p)==results['inputs'][seed][arm]['features']
            blob=torch.load(p,weights_only=True,map_location='cpu')
            assert blob['images']==[r['image'] for r in official]
            base=blob['features'].double().numpy()
            offset=reference_top_mean(base@reference['tref'].T)*cfg['joint']
            score=base@captions.T
            adjusted=score-offset[:,None]
            expected=expected_recall(adjusted,owners)
            projected,correct=d.directional(base,captions,owners,detail,clear,reference,cfg['joint'])
            for k,rowscores in expected.items():
                np.testing.assert_allclose(rowscores,projected[f'T2I_R{k}'],atol=1e-12,rtol=0)
                np.testing.assert_allclose(rowscores.mean(),results['batches'][seed]['levels'][arm+'_joint'][f'T2I_R{k}'],atol=1e-12,rtol=0)
            compare=np.einsum('nwd,nd->nw',detail,base[clear])
            recal=compare-offset[clear,None]
            np.testing.assert_array_equal(correct,compare[:,::2]>compare[:,1::2])
            np.testing.assert_array_equal(correct,recal[:,::2]>recal[:,1::2])
            # Row-wise caption order has no diagnostic ties unresolved after subtraction.
            np.testing.assert_array_equal(np.argsort(-score,kind='stable'),np.argsort(-adjusted,kind='stable'))
            trials[seed+'_'+arm]=dict(rows=len(base),captions=len(captions),detail_checks=int(correct.size),
                                      retrieval_full_order_verified=True,detail_boolean_invariance=True,
                                      adapter=blob['adapter'],features=n.sha(p))
    n.save('文找图正式独立复核.json',{'states':trials,'official_report':n.sha(n.ROOT/'文找图正式.json'),
                                  'fit':n.sha(n.ROOT/'文找图训练选择.json'),'scorer':n.sha(Path(__file__))})
    print('verified',len(trials),'fixed ensembles')


if __name__=='__main__':
    main()
