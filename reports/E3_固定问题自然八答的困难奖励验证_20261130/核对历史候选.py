"""Compare the selector against both independently archived caption-conditioned pools."""
from pathlib import Path
import sys
import json
import numpy as np
import torch

root=Path(__file__).resolve().parent
src=root.parent
sys.path.insert(0,str(root/'code'))
sys.path.insert(0,str(src/'E3_困难奖励跨图跨措辞校准_20261127/code'))
from aggregate import selection
from layout import read,sha

def main():
    previous=src/'E3_仅据图像的单次检索与双向困难奖励_20261128/pair_reward'
    checked={}
    for tag,path in [('98',src/'E3_双收益回答对的偏好训练_20261127/validation98/fresh98'),
                     ('114',src/'E3_困难奖励跨图跨措辞校准_20261127/followup_pool')]:
        old=read(previous/('逐图_'+tag+'.json'))
        weights=torch.load(path/'inputs/vectors.pt',map_location='cpu',weights_only=True)
        keys=0
        for row in old:
            name=row['image']
            scores=read(path/'scores'/(name+'.json'))
            rankings=[x['other_caption_rr'] for x in scores['items']]
            orig=torch.load(path/'readouts'/(name+'.pt'),map_location='cpu',weights_only=True)
            oriented=torch.stack([weights[name].double() @ v.double() for v in orig['visual']])
            data=dict(r2=scores['r2'],format=[0.]*8,rr=rankings,text_scores=oriented.numpy().tolist())
            votes,rr,_=selection(data)
            for arm in ['r2','strict']:
                np.testing.assert_allclose(votes[arm],row['winners'][arm],rtol=0,atol=1e-14)
                np.testing.assert_allclose(rr[arm],row['scores'][arm]['MRR'],rtol=0,atol=1e-14)
                keys+=1
        checked[tag]=dict(images=len(old),selector_and_hidden_rr_rows=keys,reference=sha(previous/('逐图_'+tag+'.json')))
    out=dict(checked=checked,source=sha(root/'code/aggregate.py'))
    f=root/'历史检索项对照核验.json'
    f.write_text(json.dumps(out,indent=2)+'\n')

if __name__=='__main__':
    torch.set_num_threads(2)
    main()
