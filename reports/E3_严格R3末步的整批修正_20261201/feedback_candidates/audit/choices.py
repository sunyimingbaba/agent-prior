"""Expose the actual texts of already selected opposing preferences, without reranking."""
from collections import Counter
from pathlib import Path
import json
import torch

root=Path(__file__).resolve().parents[1]
rows=json.loads((root/'evaluation/slots.json').read_text())
counts=Counter()
first_counts=Counter()
diffs=[]
special_cases=[]
for row in rows:
    image=row['image']
    data=torch.load(root/'samples'/(image+'.pt'),map_location='cpu',weights_only=True)
    sel=row['clean']
    for q in data['quality']:
        counts[q['category']]+=1
        if not q['reused_whole']:first_counts[q['category']]+=1
    for label, js in [('clean_eos_dual',sel['eos_dual']),('unfiltered_strict',row['all_eight']['strict'])]:
        if not js:continue
        keys=sorted(set(js+row['clean']['rank_ties']+row['all_eight']['rank_ties']))
        entries=[]
        for j in keys:
            q=data['quality'][j]
            entries.append(dict(slot=j,category=q['category'],body=q['final_body'],texts=q['text_by_round'],
                        lens=[len(seq) for seq in q['ids']],first_noise=q['historical_first_noise'],
                        cap64=q['cap64'],delta_mR_pp=row['slots'][j]['delta_mr']*100,
                        delta_correct=row['slots'][j]['delta_correct']))
        special_cases.append(dict(image=image,pair=row['pair'],attribute=row['attribute'],condition=label,
                        selected=js,clean_rank=row['clean']['rank_ties'],all_rank=row['all_eight']['rank_ties'],slots=entries))
    if sel['rank']==sel['joint']:
        continue
    choices=[]
    for k in ('rank','joint'):
        j=sel[k];scores=row['slots'][j]
        actual=data['quality'][j]
        choices.append(dict(arm=k,slot=j,category=actual['category'],rounds=actual['ids'],
                         text=actual['final_body'],delta_mR_pp=100*scores['delta_mr'],
                         AB=scores['correct'],AB_minus_EOS=scores['delta_correct']))
    diffs.append(dict(image=image,attribute=row['attribute'],pair=row['pair'],choices=choices,
                 winner_beats_all_unfiltered_rank=choices[1]['AB']>max(row['slots'][k]['correct'] for k in row['all_eight']['rank_ties'])))
out=dict(all_slot_categories=dict(counts),post_feedback_categories=dict(first_counts),opposing_preferences=diffs,
         special_cases=special_cases)
(root/'audit/opposing_texts.json').write_text(json.dumps(out,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
