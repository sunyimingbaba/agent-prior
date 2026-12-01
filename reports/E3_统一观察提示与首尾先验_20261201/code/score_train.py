"""Score actual generated features on the original-owner training gallery."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT.parent
OWNER = BASE / 'strict_full40_owner_20261201'
UNIQUE = BASE / 'strict_full40_20261201'
sys.path.insert(0, str(OWNER / 'training_audit'))
from verify import BANK, evaluate, full, read, sha


def comparison(obs, rows, pairs, visible, frozen, targets, owners, columns):
    x = obs.double().numpy()
    changed = frozen.copy()
    index = [r['gallery_index'] for r in rows]
    changed[index] = x @ visible.T
    scores = changed[:, columns]
    gold = np.arange(len(scores))[:,None] == owners[None,:]
    rec = {key:float(v.mean()) for key,v in evaluate(scores,gold).items()}
    margins = np.einsum('nwd,nd->nw',targets,x)
    members = [[m['index'] for m in q['members']] for q in pairs]
    both = (margins[members]>0).all(1)
    return dict(mR=float(np.mean(list(rec.values()))),**rec,ab_correct=int((margins>0).sum()),
                pair_wordings_correct=int(both.sum())),margins


def main():
    torch.set_num_threads(1)
    src = ROOT/'train40'
    loaded = read(src/'complete.json')
    assert sha(src/'results.pt') == loaded['features']
    assert sha(src/'source.json') == loaded['sources']
    outputs = torch.load(src/'results.pt',weights_only=True,map_location='cpu')
    rows = read(full.SOURCE/'inputs/roster.json')['rows']
    assert [o['image'] for o in outputs] == [r['image'] for r in rows]
    assert all(sha(src/'records'/(r['image']+'.pt'))==loaded['records'][r['image']] for r in rows)
    assert read(src/'source.json')['adapter']==full.INITIAL
    pairs = read(full.SOURCE/'inputs/pairs.json')
    with np.load(full.SOURCE/'inputs/gallery.npz') as gallery:
        native = torch.load(BANK,map_location='cpu',weights_only=True)['features']
        visible = native[gallery['visible_ids']].double().numpy()
        frozen = gallery['sim'].copy()
    locks = read(OWNER/'inputs/visible_occurrences.json')
    assert locks['gallery']==sha(full.SOURCE/'inputs/gallery.npz')
    owners,columns=np.array(locks['owners']),np.array(locks['columns'])
    sources={key:torch.load(path/'inputs/vectors.pt',map_location='cpu',weights_only=True) for key,path in full.prior.PANELS.items()}
    targets=torch.stack([sources[r['panel']][r['image']][:4] for r in rows]).double().reshape(40,2,2,-1).numpy()
    targets=targets[:,:,0]-targets[:,:,1]
    saved=torch.load(UNIQUE/'evidence/start/visuals.pt',map_location='cpu',weights_only=True)
    assert torch.equal(saved['visual'],torch.stack([o['baseline'] for o in outputs]))
    operands={key:torch.stack([o[key] for o in outputs]).double() for key in ('baseline','first','terminal')}
    operands['mixed']=(operands['first']+operands['terminal'])/2
    stats,margins={},{}
    for label,vector in operands.items():
        stats[label],margins[label]=comparison(vector,rows,pairs,visible,frozen,targets,owners,columns)
    history=read(OWNER/'evidence/start/metrics.json')
    assert all(abs(stats['baseline'][k]-v)<1e-10 for k,v in history.items() if k in stats['baseline'])
    counts=dict(Counter(o['quality']['category'] for o in outputs))
    def pass_control(v,base):
        return v['mR']>base['mR']+1e-12 and all(v[k]>=base[k] for k in ('ab_correct','pair_wordings_correct'))
    chosen=None
    if pass_control(stats['terminal'],stats['baseline']):
        chosen='terminal'
    elif pass_control(stats['mixed'],stats['baseline']) and all(stats['mixed'][k]>=stats['first'][k] for k in
          ('ab_correct','pair_wordings_correct')) and any(stats['mixed'][k]>stats['first'][k]+1e-12 for k in ('mR','ab_correct','pair_wordings_correct')):
        chosen='mixed'
    evidence=[]
    for i,(row,out) in enumerate(zip(rows,outputs,strict=True)):
        evidence.append(dict(image=row['image'],pair=row['pair'],category=out['quality']['category'],
                        turns=len(out['actions']),tokens=sum(map(len,out['actions'])),
                        margins={k:v[i].tolist() for k,v in margins.items()}))
    result=dict(stats=stats,selected=chosen,quality=counts,rows=evidence,lock=sha(ROOT/'lock.json'),features=loaded['features'])
    full.save(src/'scores.json',result)
    print(json.dumps({k:v for k,v in result.items() if k!='rows'},indent=2))


if __name__=='__main__':
    main()
