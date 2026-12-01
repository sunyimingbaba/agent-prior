"""Append real single-shot observations for the additional UCM training pairs."""
from collections import Counter
from pathlib import Path
import sys

import torch

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT.parent
UNIQUE=BASE/'strict_full40_20261201'
PREVIOUS=BASE/'calibrated_r3_projection_20261201'
sys.path[:0]=[str(UNIQUE/'replay_fix'),str(PREVIOUS/'code')]
import constrained as c
import resume_two_heads as exact

full=c.full
full.ROOT=ROOT
OUT=ROOT/'baseline'
full.OUT=OUT
read,sha,save=full.prior.read,full.sha,full.save


class Data(exact.Runner):
    def __init__(self):
        full.OUT=UNIQUE/'evidence'
        try:
            super().__init__()
        finally:
            full.OUT=OUT
        source=full.SOURCE/'inputs/rows.json'
        all_rows=read(source)
        old={z['image']:z for z in self.rows}
        obs={z['image']:z for z in self.start_obs}
        examples={r['image']:e for r,e in zip(self.rows,self.examples,strict=True)}
        for r in all_rows:
            assert r['split']=='train'
            if r['image'] in old:
                assert old[r['image']]==r
        assert len(all_rows)==216 and len(old)==len(obs)==40
        assert len({x['rgb_sha256'] for x in all_rows})==216
        pair_counts=Counter(r['pair'] for r in all_rows)
        assert len(pair_counts)==108 and set(pair_counts.values())=={2}
        self.rows=list(self.rows)+[r for r in all_rows if r['image'] not in old]
        self.start_cache=obs
        table=full.prior.table('train')
        for row in self.rows[40:]:
            panel=row['panel']
            file=full.prior.ARCHIVE/'records'/panel/(row['image']+'.pt')
            assert sha(file)==row['source_record_sha256']
            src=torch.load(file,map_location='cpu',weights_only=True)
            assert src['feedback']==row['feedback'] and src['query']==full.prior.QUERY
            image=full.prior.pixels(table,{k:row[k] for k in ('image','row','rgb_sha256','split')})
            batch=self.proc(text=[src['template']],images=[image],return_tensors='pt')
            assert torch.equal(batch.input_ids,src['context_ids'][0])
            assert full.prior.tensor_sha(batch.pixel_values)==src['pixel_values']
            examples[row['image']]=(image,batch)
        self.examples=[examples[r['image']] for r in self.rows]
        save(ROOT/'data_proof.json',dict(train216=sha(source),initial=full.INITIAL,
              start40=sha(UNIQUE/'evidence/start/greedy.pt'),
              facts={r['image']:{k:r[k] for k in ('pair','side','attribute','rgb_sha256','gallery_index','source_record_sha256')}
                     for r in self.rows},case_count=216))

    def observe(self,epoch,reuse40=False):
        target=ROOT/epoch
        records=target/'records'
        records.mkdir(parents=True,exist_ok=True)
        result=[]
        digests={}
        weights=full.prior.param_digest(self.named)
        for i,(row,(image,example)) in enumerate(zip(self.rows,self.examples,strict=True)):
            name=row['image']
            if reuse40 and name in self.start_cache:
                value=self.start_cache[name]
                assert value['rgb']==row['rgb_sha256']
            else:
                p=records/(name+'.pt')
                if p.exists():
                    item=torch.load(p,map_location='cpu',weights_only=True)
                    assert item['weights']==weights and item['row']==name
                    value=item['observation']
                else:
                    value=self.fine.generate(self.model,self.proc,row,image,example)
                    full.tensor_save(p,dict(weights=weights,row=name,observation=value))
                digests[name]=sha(p)
            result.append(value)
            if (i+1)%24==0:
                print(epoch,i+1,flush=True)
        assert [x['image'] for x in result]==[x['image'] for x in self.rows]
        assert all(r['rgb_sha256']==z['rgb'] for r,z in zip(self.rows,result,strict=True))
        data=target/'greedy.pt'
        full.tensor_save(data,result)
        features=target/'visuals.pt'
        full.tensor_save(features,dict(images=[o['image'] for o in result],
                         visual=torch.stack([o['visual'] for o in result]),weights=weights))
        save(target/'complete.json',dict(initial=full.INITIAL,proof=sha(ROOT/'data_proof.json'),
             weights=weights,prior=sha(data),features=sha(features),new=len(digests),files=digests,
             tools=sum(len(z['calls']) for z in result),
             tokens=Counter(sum(map(len,z['actions'])) for z in result)))
        return result


def main():
    locks=read(ROOT/'collection_lock.json')
    assert all(sha(ROOT/k)==v for k,v in locks['own'].items())
    assert all(sha(BASE/k)==v for k,v in locks['source'].items())
    dataset=Data()
    dataset.observe('baseline',reuse40=True)


if __name__=='__main__':
    main()
