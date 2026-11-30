"""Fit a training-only native-text scene head and freeze two independently calibrated thresholds."""
from collections import Counter, defaultdict
from pathlib import Path
import hashlib,io,json,sys,time
import numpy as np
import torch
from PIL import Image
from scipy.stats import beta

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'audit'));sys.path.insert(0,str(HERE.parent/'semantic_fusion'))
from image_inputs import ASSETS,CUP,FORM,FINE,OLD,REPORTS,tables,load,read,sha
from encode import TextReader,CheckpointCallback,BackboneCallback,inference,clip

def save(path,z):
    path.write_text(json.dumps(z,ensure_ascii=False,indent=2)+'\n')
def classify(x,model):
    logits=x.double().numpy()@model['W']+model['b']
    logits[:,~np.isin(np.arange(logits.shape[1]),model['supported'])]=-np.inf
    order=np.argsort(-logits,axis=1,kind='stable')
    return order[:,0],np.take_along_axis(logits,order[:,:1],axis=1)[:,0]-np.take_along_axis(logits,order[:,1:2],axis=1)[:,0]
def key(t):
    return hashlib.sha256(np.asarray(t,dtype='<i4').tobytes()).hexdigest()
def threshold(pred,truth,confidence,options):
    out=[]
    for cutoff in options:
        where=confidence>=cutoff;n=int(where.sum());good=int((pred[where]==truth[where]).sum())
        lower=float(beta.ppf(.05/24,good,n-good+1)) if good else 0.
        out.append(dict(cutoff=cutoff,n=n,correct=good,lower=lower,accepted=n>=30 and lower>=.90))
    eligible=[d for d in out if d['accepted']]
    chosen=sorted(eligible,key=lambda d:(-d['n'],d['cutoff']))[0]['cutoff'] if eligible else None
    return {'cutoff':chosen,'details':out}
def reader():
    path=ASSETS/'experiment_archive_2026-09/checkpoints/ucm_main_domain_tool.ckpt'
    with torch.serialization.safe_globals([(CheckpointCallback,'pytorch_lightning.callbacks.model_checkpoint.ModelCheckpoint'),
                                           (BackboneCallback,'__main__.MyBackboneFinetuning')]):
        orig=torch.load(path,map_location='cpu',weights_only=True,mmap=True)
    return TextReader(orig['state_dict']).float().eval(),inference(CUP/'CUP/vilt/modules/vilt_module.py')

@torch.inference_mode()
def main():
    assert sha(HERE/'事前口径.md')=='9eb837c1b1a3101f37f1a16c408e940d1def202c53c517ba29fb69c2797b8f53'
    native_dir=next(REPORTS.glob('E3-1_奖励一致性*/空间关系候选*/native'));native=load(native_dir/'features.pt')
    train_bank={key(t):i for i,t in enumerate(native['tokens'])};assert len(train_bank)==len(native['features'])
    tb=tables();metadata={}
    for split in ('train','val'):
        table=tb[split];rows=[]
        for i in range(len(table)):
            im=Image.open(io.BytesIO(table['image'][i].as_py())).convert('RGB');nm=table['path'][i].as_py()
            rows.append(dict(image=nm,rgb=hashlib.sha256(im.tobytes()).hexdigest(),label=(int(Path(nm).stem)-1)//100,
                             captions=table['caption'][i].as_py()))
        metadata[split]=rows
    official=read(FORM/'inputs/ucm.json'); extra=read(OLD/'extra164/inputs/rows.json')
    fine=read(FINE/'inputs/panel.json');official_pixels={r['rgb_sha256'] for r in official};extra_pixels={r['rgb_sha256'] for r in extra}
    source_pixels={s:{r['rgb'] for r in rows} for s,rows in metadata.items()}
    target_pixels=official_pixels|extra_pixels
    retained={s:sorted((r for r in rows if r['rgb'] not in target_pixels and (s=='val' or r['rgb'] not in source_pixels['val'])),key=lambda r:r['rgb']) for s,rows in metadata.items()}
    full={r['rgb_sha256']:r for r in fine+extra};eval_sentences=set()
    for r in official+extra:
        eval_sentences.update(r['captions'])
        if r['rgb_sha256'] in full:
            rel=full[r['rgb_sha256']];eval_sentences.update(rel['D']+rel['E'])
    all_sentences=sorted(eval_sentences|{x for rows in retained.values() for r in rows for x in r['captions']})
    all_tokens=clip.tokenize(all_sentences,context_length=61,truncate=True)
    mapping={x:key(t) for x,t in zip(all_sentences,all_tokens,strict=True)}
    tokens_by_key={mapping[x]:t for x,t in zip(all_sentences,all_tokens,strict=True)}
    forbid={mapping[s] for s in eval_sentences}
    valall={mapping[s] for r in retained['val'] for s in r['captions']}
    labels=defaultdict(set)
    for r in retained['train']:
        for s in r['captions']:
            k=mapping[s]
            if k not in forbid|valall:labels[k].add(r['label'])
    train=sorted((k,next(iter(v))) for k,v in labels.items() if len(v)==1)
    supported=sorted({c for k,c in train})
    assert set(range(21))-set(supported)=={0,5}
    assert set(k for k,c in train).issubset(train_bank)
    xx=native['features'][[train_bank[k] for k,c in train]].double().numpy()
    yy=np.eye(21)[[c for k,c in train]]
    center=xx.mean(0); mu=yy.mean(0); xx-=center
    W=np.linalg.solve(xx.T@xx+np.eye(xx.shape[1]),xx.T@(yy-mu));bias=mu-center@W
    model={'W':W,'b':bias,'supported':np.array(supported)}
    chosen=[];used=set();seen_pixels=set()
    for r in retained['val']:
        if r['rgb'] in seen_pixels: continue
        seen_pixels.add(r['rgb'])
        available=sorted({mapping[s] for s in r['captions']}-forbid-used)
        if available:
            k=available[0];chosen.append((r['rgb'],k,r['label']));used.add(k)
    train_groups={k for k,_ in train}
    assert not train_groups&(forbid|used) and not forbid&used
    missing=[k for _,k,_ in chosen if k not in train_bank]
    vectors={k:native['features'][train_bank[k]] for _,k,_ in chosen if k in train_bank}
    if missing:
        module,forward=reader()
        for blk in range(0,len(missing),16):
            names=missing[blk:blk+16];v=forward(module,torch.stack([tokens_by_key[k] for k in names]))['text_feats']
            vectors.update({k:x for k,x in zip(names,v,strict=True)})
    text_pred,text_conf=classify(torch.stack([vectors[k] for _,k,_ in chosen]),model)
    tcheck=threshold(text_pred,np.array([c for _,_,c in chosen]),text_conf,[0.,.025,.05,.10,.15,.20,.25,.30,.40,.50,.60,.70])
    while not (HERE/'验证图像分类.json').exists():time.sleep(3)
    preds=read(HERE/'验证图像分类.json')['rows'];vr=[r for i,r in enumerate(retained['val']) if i==0 or retained['val'][i-1]['rgb']!=r['rgb']]
    iv=[r for r in vr if preds[r['rgb']]['pred'] in supported]
    icheck=threshold(np.array([preds[r['rgb']]['pred'] for r in iv]),np.array([r['label'] for r in iv]),
                     np.array([preds[r['rgb']]['confidence'] for r in iv]),[0.,.15,.20,.25,.30,.35,.40,.50,.60,.70,.80,.90])
    save(HERE/'训练与校准名册.json',dict(fit=[dict(token=k,label=c) for k,c in train],
        calibration_images=[r['rgb'] for r in vr],calibration_text=[dict(rgb=g,token=k,label=c) for g,k,c in chosen]))
    path=HERE/'文本场景线性头.npz';np.savez(path,**model)
    lock=dict(protocol=sha(HERE/'事前口径.md'),amendment=sha(HERE/'文本覆盖补充口径.md'),supported=supported,full_21_classes_covered=False,implementation=sha(Path(__file__)),model=sha(path),roster=sha(HERE/'训练与校准名册.json'),
              original_features=sha(native_dir/'features.pt'),verify_text=sha(HERE.parent/'semantic_fusion/原生文本编码校验.json'),
              verify_images=sha(HERE/'验证图像分类.json'),text=tcheck,image=icheck,
              source_prediction_heads_training_overlap={'formal':len(source_pixels['train']&official_pixels),'extra':len(source_pixels['train']&extra_pixels)},
              retained_unique_photos={s:len({r['rgb'] for r in rows}) for s,rows in retained.items()},n_text_fit=len(train),fit_classes=dict(Counter(c for _,c in train)),
              n_ambiguous_train_texts_discarded=sum(len(z)>1 for z in labels.values()),n_text_calibration=len(chosen),n_image_calibration=len(vr),n_supported_image_calibration=len(iv),
              n_eval_text_tokens_excluded=len(forbid),n_text_calibration_newly_encoded=len(missing),fitted_tokens_overlapping_calibration_or_evaluation=0,
              image_development_overlapping_evaluation=len(({r['rgb'] for rows in retained.values() for r in rows})&target_pixels))
    save(HERE/'校准锁定.json',lock)
if __name__=='__main__':
    torch.set_num_threads(4);main()
