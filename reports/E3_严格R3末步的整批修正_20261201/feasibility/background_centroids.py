"""Apply one frozen first-action route to the disjoint remainder of the training reward gallery."""
from pathlib import Path
import numpy as np
import torch,json
import natural_routes as n
from paired_training_check import diagnostics


def main():
    here=Path(__file__).parent
    lock=n.read(here/'background_lock.json')
    for name,h in lock['code'].items():assert n.sha(here/name)==h
    roster=n.read(n.GAL/'roster.json')['rows'];rows=n.read(n.GAL/'rows.json')
    with np.load(n.GAL/'gallery.npz') as z:
        names=z['images'].tolist();gold=z['gold'];visible=z['visible_ids']
    assert len(names)==216 and len(rows)==216 and all(names[row['gallery_index']]==row['image'] for row in rows)
    text=torch.load(n.BASE/'relation_candidates_20261120/native/features.pt',weights_only=True,map_location='cpu')['features'][visible].double().numpy()
    train=np.array([names.index(r['image']) for r in roster]); ts=set(train)
    test=np.array([i for i in range(216) if i not in ts])
    train_pairs={r['pair'] for r in roster}
    assert len(train_pairs)==20 and not (train_pairs & {r['pair'] for r in rows if r['gallery_index'] in test})
    bank={}
    for tag,folder in [('98','joint_answer_pairs_20261127/fresh98'),('118','hard_reward_calibration_20261127/followup_pool')]:
        rawindex=n.read(n.SOURCE/'records'/tag/'complete.json')
        feat=n.BASE/'candidate_joint_mr_20261130/features/data'/(tag+'.npz')
        assert n.sha(feat)==lock['feature_sha'][tag]
        hard=torch.load(n.BASE/folder/'inputs/vectors.pt',weights_only=True,map_location='cpu')
        with np.load(feat) as d:
            for i,nm in enumerate(d['images']):
                name=str(nm);file=n.SOURCE/'records'/tag/(name+'.pt')
                assert n.sha(file)==rawindex['files'][name]
                rec=torch.load(file,weights_only=True,map_location='cpu')
                assert rec['adapter']==lock['initial'] and rec['query']==lock['question']
                sig=[n.sig(a) for a in rec['actions']]
                e=sig.index(n.EOS) if n.EOS in sig else -1;t=sig.index(n.TOOL) if n.TOOL in sig else -1
                v=d['visual'][i].astype(float);hs=hard[name][:4].double().numpy()
                bank[name]=(v,v@(hs[::2]-hs[1::2]).T,e,t,rec['terminal_hidden'][e].double().numpy() if e>=0 else None)
    vis=np.stack([bank[k][0] for k in names]);ab=np.stack([bank[k][1] for k in names])
    e=np.array([bank[k][2] for k in names]);t=np.array([bank[k][3] for k in names])
    trcols=gold[train].any(0)
    s=vis[train]@text[trcols].T
    _,lab=n.choose(s,ab[train],gold[train][:,trcols],e[train],[[k] if k>=0 else [] for k in t[train]],train)
    use=t[train]>=0
    h=np.stack([bank[names[j]][4] for j in train[use]]);mid=h.mean(0);h=h-mid;h/=np.linalg.norm(h,axis=1,keepdims=True)
    y=np.array(lab)[use];a=h[y].mean(0);b=h[~y].mean(0)
    vec=a/np.linalg.norm(a)-b/np.linalg.norm(b)
    def measure(idx):
        cols=gold[idx].any(0)&~trcols
        assert gold[idx][:,cols].any(1).all()
        score=np.array([(bank[names[j]][4]-mid)@vec for j in idx])
        result=diagnostics(vis[idx]@text[cols].T,ab[idx],gold[idx][:,cols],e[idx],t[idx],score>0)
        result.update(images=len(idx),captions=int(cols.sum()),mr_before=float(np.mean([c['before'] for c in result['recalls'].values()])),
                      mr_after=float(np.mean([c['after'] for c in result['recalls'].values()])),
                      delta_mr_pp=float(np.mean([c['delta_pp'] for c in result['recalls'].values()])))
        return result
    eligible=test[(e[test]>=0)&(gold[test][:,~trcols].any(1))]
    natural=eligible[t[eligible]>=0]
    result=dict(protocol=n.sha(here/'background_lock.json'),train_images=len(train),label_both=int(sum(use)),
                label_beneficial=int(y.sum()),source_other_images=len(test),with_eos=int(sum(e[test]>=0)),with_both=int(sum((e[test]>=0)&(t[test]>=0))),
                retained_after_caption_filter=len(eligible),no_pixel_overlap=not bool({bank_key for bank_key in [r['rgb_sha256'] for r in roster]} & {r['rgb_sha256'] for r in rows if r['gallery_index'] in test}),
                primary_both=measure(natural),supplemental=measure(eligible))
    (here/'background_centroids.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(len(natural),len(eligible))
if __name__=='__main__':main()
