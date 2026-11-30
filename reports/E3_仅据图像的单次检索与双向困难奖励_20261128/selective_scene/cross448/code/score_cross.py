"""Apply the sealed UCM selective operator and faithfully resample paired RSITMD image units."""
from pathlib import Path
import sys,hashlib,gzip,json,importlib.util
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1];SEL=ROOT.parent;STAGE=SEL.parent
def read(f):return json.loads(f.read_bytes())
def sha(f):
    with f.open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()
def dump(f,x):f.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')
def mod(f,name):
    sp=importlib.util.spec_from_file_location(name,f);m=importlib.util.module_from_spec(sp);sp.loader.exec_module(m);return m
def main():
    gate=read(ROOT/'inputs/gate.json');lock=read(ROOT/'inputs/manifest.json');dest=ROOT/'results/跨库筛选.json'
    assert gate['lock']==sha(ROOT/'inputs/manifest.json') and sha(SEL/'结果.json')==gate['ucm_result']
    if gate['branch']=='skip':
        dump(dest,dict(status='skipped',independent_ucm_val=gate['validation_eligible'],ucm_system_gain=gate['system_gain'],
                       cross_domain_replication=None,new_weight_image_outputs=0,gate=sha(ROOT/'inputs/gate.json')));return
    assert gate['validation_eligible']==0 and gate['system_gain']
    assert sha(SEL/'calibrate.py')==lock['classify'] and sha(SEL/'score.py')==lock['score_method']
    # The old RSITMD rescoring file is also named score.py. Load it before adding the selective operator directory.
    old=mod(STAGE/'semantic_fusion/cross448/code/score_cross.py','prior_capture')
    old.ROOT=ROOT
    sys.path.insert(0,str(SEL))
    select=mod(SEL/'score.py','selective_ranking_operator')
    model,thresholds,labels=select.context()
    assert thresholds['model']==sha(SEL/'文本场景线性头.npz') and gate['thresholds']==sha(SEL/'校准锁定.json')
    rows=read(ROOT/'inputs/roster.json');donors=read(ROOT/'inputs/donors.json');names=[r['image'] for r in rows]
    original=(STAGE.parent/'E3-2_UCM与RSITMD独立复验_20261124/results/rsitmd_text.pt')
    assert sha(original)==lock['external']['gallery_text']
    bank=torch.load(original,map_location='cpu',weights_only=True);pos=bank['caption_order'].numpy().reshape(448,5)
    txt=bank['native'];tp,tc=select.classify(txt,model)
    src=ROOT if gate['source']=='self' else STAGE/gate['source']
    verified=read(src/'inputs/verified.json');assert len(verified['items'])==448
    feedback={r['rgb']:r['feedback'] for r in rows}
    assert all(verified['items'][r]['feedback']==f for r,f in feedback.items())
    masks={};counts={}
    for condition in ('real','shuffled','none'):
        keys=[donors[r['rgb']] if condition=='shuffled' else r['rgb'] for r in rows]
        outputs=[feedback[k].split(', ')[0].rsplit(' (',1) for k in keys]
        il=np.array([labels.index(c) for c,v in outputs]);ic=np.array([float(v[:-1]) for c,v in outputs])
        invalid=select.conflicts(tp,tc,il,ic,model,thresholds)
        if condition=='none':invalid[:]=False
        masks[condition]=invalid
        counts[condition]=dict(comparisons=448*2240,demoted=int(invalid[:,pos.ravel()].sum()),
                               positive=2240,demoted_positive=int(invalid[np.arange(448)[:,None],pos].sum()))
    values={};archives={};raw=[]
    ks=('I2T_R1','I2T_R5','I2T_R10','T2I_R1','T2I_R5','T2I_R10','mR')
    for tag in gate['tags']:
        features,archives[tag]=old.capture(tag,src,rows,lock,gate)
        baseline=old.previous.independent(features,bank,'native')[1]
        score=features.double().numpy()@txt.double().numpy().T
        for cond,mask in masks.items():
            matrix=select.ordered(score,mask)[:,pos.ravel()];hits=[]
            for i in range(448):
                gt=np.arange(i*5,i*5+5);hin=old.previous.tie_hits(matrix[i],gt)
                hout=np.mean([old.previous.tie_hits(matrix[:,j],[i]) for j in gt],axis=0)
                hits.append(list(hin)+list(hout))
            hits=np.array(hits);v=np.column_stack((hits,hits.mean(1)))
            if cond=='none':np.testing.assert_allclose(hits,baseline/np.array([1,1,1,5,5,5]),atol=1e-12,rtol=0)
            values[tag.removesuffix('none')+cond]=v
            raw.extend(dict(image=r['image'],tag=tag,condition=cond,recalls=x.tolist()) for r,x in zip(rows,v))
    levels={};effects={}
    for arm in ('strict','r2'):
        for condition in masks:
            name=arm+'_'+condition
            levels[name]={k:select.metric(np.stack([values[s+'_'+name][:,j] for s in 'ab']),names,False) for j,k in enumerate(ks)}
    for a,b in [(r+'_real',r+'_'+c) for r in ('strict','r2') for c in ('none','shuffled')]+[('strict_'+c,'r2_'+c) for c in masks]:
        effects[a+'-'+b]={k:select.metric(np.stack([values[s+'_'+a][:,j]-values[s+'_'+b][:,j] for s in 'ab']),names,False)
                           for j,k in enumerate(ks)}
    ok=all(effects['strict_real-strict_'+c]['mR']['interval'][0]>0 for c in ('none','shuffled'))
    dump(dest,dict(status='complete',images=448,captions=2240,levels=levels,comparisons=effects,trigger_counts=counts,
                   cross_domain_replication=ok,new_weight_image_outputs=0 if gate['first_priors_reused'] else 1792,
                   source=gate['source'],gate=sha(ROOT/'inputs/gate.json')))
    with gzip.open(ROOT/'results/逐图召回.jsonl.gz','wt') as out:
        for row in raw:out.write(json.dumps(row)+'\n')
    dump(ROOT/'archive/index.json',archives)
    dump(ROOT/'results/complete.json', {str(p.relative_to(ROOT)):sha(p) for p in [dest,ROOT/'results/逐图召回.jsonl.gz',ROOT/'archive/index.json']})
if __name__=='__main__':torch.set_num_threads(2);main()
