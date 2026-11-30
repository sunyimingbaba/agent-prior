"""For the 106 annotated images, cross-tabulate matched recall and detail changes."""
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
CONTRASTS=[('joint','rank'),('rank','new40'),('joint','strict40'),('joint','new40')]


def read(path):
    return json.loads(path.read_bytes())


def sign(values):
    return np.where(values>1e-12,1,np.where(values< -1e-12,-1,0))


def tabulate(recall,detail):
    r,d=sign(recall),sign(detail)
    words=('down','tied','up')
    table={word:{w:int(np.count_nonzero((r==i-1)&(d==j-1))) for j,w in enumerate(words)} for i,word in enumerate(words)}
    assert sum(sum(row.values()) for row in table.values())==len(recall)==106
    return dict(images=106,recall_by_detail=table,changed_either=int(np.count_nonzero((r!=0)|(d!=0))),
                recall_up_detail_maintained=int(np.count_nonzero((r>0)&(d>=0))),mean_recall_change=float(recall.mean()),
                mean_detail_change=float(detail.mean()))


def main():
    result={'batches':{},'sources':{},'three_seed_mean_by_image':{}}
    diffs={}
    anchor_keys=None
    for batch in 'abc':
        folder=ROOT/'evaluation'/batch/'formal'
        p=folder/'per_image.jsonl.gz'
        summary=read(folder/'summary.json')
        sha=hashlib.sha256(p.read_bytes()).hexdigest()
        assert sha==summary['per_image']
        result['sources'][batch]=sha
        with gzip.open(p,'rt') as f: rows=[json.loads(line) for line in f]
        fine={s['rgb']:s for s in rows if s['panel']=='first106'}
        formal={s['rgb']:s for s in rows if s['panel']=='official'}
        assert len(fine)==106 and len(formal)==210 and fine.keys()<=formal.keys()
        keys=sorted(fine)
        if anchor_keys is None:anchor_keys=keys
        assert anchor_keys==keys
        result['batches'][batch]={}
        for a,b in CONTRASTS:
            tag=a+'-'+b
            recall=np.asarray([formal[k]['arms'][a]['mR']-formal[k]['arms'][b]['mR'] for k in keys])
            detail=np.asarray([fine[k]['arms'][a]['DE']-fine[k]['arms'][b]['DE'] for k in keys])
            assert np.all(np.isin(detail,[-1,-.5,0,.5,1]))
            np.testing.assert_allclose(detail.mean(),summary['panels']['first106']['contrasts'][tag]['DE']['mean'],atol=1e-12)
            result['batches'][batch][tag]=tabulate(recall,detail)
            diffs.setdefault(tag,[]).append(np.stack([recall,detail]))
    for tag,sets in diffs.items():
        result['three_seed_mean_by_image'][tag]=tabulate(*np.mean(sets,axis=0))
    Path(__file__).with_suffix('.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
if __name__=='__main__':main()
