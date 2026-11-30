"""Describe confidence and demotion of sentences from classes absent in the training set."""
from collections import Counter
from pathlib import Path
import numpy as np
import torch
from calibrate import HERE,REPORTS,tables,reader,load,read,key,clip,save,classify
from score import context,conflicts

@torch.inference_mode()
def main():
    table=tables()['val'];model,lock,classes=context()
    raster={r['image']:(r['pred'],r['confidence']) for r in read(HERE/'验证图像分类.json')['rows'].values()}
    bank=load(next(REPORTS.glob('E3-1_奖励一致性*/空间关系候选*/native/features.pt')))
    native={key(t):v for t,v in zip(bank['tokens'],bank['features'],strict=True)}
    unsupported=set(range(21))-set(model['supported']);selected=[]
    names=table['path'].to_pylist()
    for i,(name,caps) in enumerate(zip(names,table['caption'].to_pylist(),strict=True)):
        sid=(int(Path(name).stem)-1)//100
        if sid in unsupported:
            for cap in caps:selected.append((i,sid,cap))
    text=clip.tokenize([r[2] for r in selected],context_length=61,truncate=True)
    missing={key(t):t for t in text if key(t) not in native}
    if missing:
        m,enc=reader();keys=list(missing)
        for j in range(0,len(keys),16):
            ids=keys[j:j+16];vec=enc(m,torch.stack([missing[k] for k in ids]))['text_feats']
            native.update(dict(zip(ids,vec,strict=True)))
    pr,confidence=classify(torch.stack([native[key(t)] for t in text]),model)
    f=lock['text']['cutoff'];valid=np.zeros(len(pr),bool) if f is None else confidence>=f
    il=np.array([raster[n][0] for n in names]);ic=np.array([raster[n][1] for n in names])
    demote=conflicts(pr,confidence,il,ic,model,lock)
    cal=read(HERE/'训练与校准名册.json')
    records={}
    for c in sorted(unsupported):
        ix=[j for j,r in enumerate(selected) if r[1]==c]
        rset=[selected[j][0] for j in ix]
        records[classes[c]]=dict(val_images=len(set(rset)),caption_slots=len(ix),distinct_tokens=len({key(text[j]) for j in ix}),
            present_in_disjoint_text_calibration=sum(r['label']==c for r in cal['calibration_text']),
            assigned_supported_class=int(sum(pr[j] in model['supported'] for j in ix)),text_confidence_pass=int(valid[ix].sum()),
            assigned_labels=dict(Counter(classes[pr[j]] for j in ix)),all_gallery_comparisons=len(ix)*len(il),
            all_gallery_demotions=int(demote[:,ix].sum()),true_image_pairs_demoted=int(demote[rset,ix].sum()),
            actual_image_predicted_unsupported=sum(int(il[j]) in unsupported for j in set(rset)))
    save(HERE/'校准未覆盖类的验证误触发.json',dict(scenes=records,calibration_text_scene_counts=dict(Counter(classes[r['label']] for r in cal['calibration_text']))))
if __name__=='__main__':
    torch.set_num_threads(2);main()
