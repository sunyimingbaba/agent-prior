"""Estimate paired sample uncertainty for the two single policies and their earlier seed means."""
from importlib.util import module_from_spec,spec_from_file_location
from pathlib import Path
import gzip,json,sys
import numpy as np
import torch
from common import ROOT,sha,read,dump
OLD=ROOT.parent/'image_only';TRAIN=ROOT.parent/'first_round'
sys.path.insert(0,str(OLD/'code'))
spec=spec_from_file_location('single_image_readout',OLD/'code/score.py');core=module_from_spec(spec);spec.loader.exec_module(core)
from single_scores import boot

def estimate(v,units,extra):
    if not extra:
        return {k:{t:o for t,o in boot(x,np.ones(len(units)),units).items() if t in ('mean','interval')} for k,x in v.items()}
    labels=sorted(set(units));n=len(labels);ix=np.array([labels.index(p) for p in units]);rng=np.random.default_rng(271127)
    draws=rng.multinomial(n,np.full(n,1/n),size=20000)
    out={}
    for k,z in v.items():
        valid=np.isfinite(z)
        total=np.bincount(ix[valid],weights=z[valid],minlength=n);num=np.bincount(ix[valid],minlength=n)
        out[k]=dict(mean=float(np.nanmean(z)),interval=np.quantile((draws@total)/(draws@num),[.025,.975]).tolist(),images=int(valid.sum()))
    return out
def main():
    pin=read(ROOT/'inputs/merge_lock.json')
    assert all(sha(ROOT/f)==h for f,h in pin['files'].items()) and all(sha(OLD/f)==h for f,h in pin['common'].items())
    lk=read(ROOT/'inputs/manifest.json');sv=read(ROOT/'inputs/server_lock.json');assert sv['manifest']==sha(ROOT/'inputs/manifest.json')
    assert sha(ROOT/'inputs/权重核查_remote.json')==lk['weight_checks']
    query=lk['query'];roster=read(ROOT/'inputs/roster.json');fb=read(ROOT/'feedback_verified.json')['checks']
    g=read(core.FORM/'inputs/ucm.json');ids={r['rgb_sha256']:i for i,r in enumerate(g)}
    fine=[r for r in read(core.FINE/'inputs/panel.json') if r['rgb_sha256'] in ids]
    e=read(core.OLD/'extra164/inputs/rows.json');panels={'official':g,'first106':fine,'extra164':e}
    hard=torch.load(core.FINE/'records/text.pt',weights_only=True);native=torch.load(core.FORM/'results/ucm_text.pt',weights_only=True);et=torch.load(core.OLD/'extra164/inputs/texts.pt',weights_only=True)
    cols=native['caption_order'].numpy().reshape(210,5);assets={};rows=[];metrics={};calls={}
    source=TRAIN/'evaluation/results/逐图指标.jsonl.gz'
    assert sha(source)==pin['previous_per_image'] and sha(TRAIN/'evaluation/results/单次检索.json')==pin['previous_summary']
    with gzip.open(source,'rt') as f:historical={(r['seed'],r['arm'],r['panel'],r['image']):r for r in map(json.loads,f)}
    for arm in ('r2','strict'):
        runtime=read(ROOT/'inputs'/('运行模块_'+arm+'.json')); assert len(runtime['actual_scales'])==292 and set(runtime['actual_scales'].values())=={1.}
        assert runtime['adapter']==lk['policies'][arm]['adapter']
        vec={};calls[arm]={}
        for p in ('official','extra'):
            sub=[r for r in roster if r['panel']==p]
            vec[p],assets[arm+'_'+p]=core.inspect(ROOT,arm,p,sub,lk,sv,fb)
            original={}
            for s in 'ab':
                oldfolder=TRAIN/'evaluation/records'/(s+'_'+arm)/p;proof=read(oldfolder/'complete.json')
                ns=[r['image'] for r in sub];original[s]=[]
                for n in ns:
                    of=oldfolder/(n+'.pt');assert sha(of)==proof['images'][n]
                    original[s].append(len(torch.load(of,weights_only=True)['calls']))
                original[s]=np.asarray(original[s])
            current=np.array([len(torch.load(ROOT/'records'/arm/p/(r['image']+'.pt'),weights_only=True)['calls']) for r in sub])
            units=[r['image'] for r in sub] if p=='official' else [r['pair'] for r in e]
            rate=(original['a']+original['b'])/2
            calls[arm][p]=dict(new_calls=int(current.sum()),new_images_requesting=int((current>0).sum()),
                                original_calls=[int(original[s].sum()) for s in 'ab'],
                                paired_change=estimate({'calls_per_image':current-rate},units,p=='extra'))
        metrics[arm]={'official':core.calculate('official',vec['official'],g),'first106':core.details(vec['official'],fine,ids,cols,native,hard),
                      'extra164':core.metrics_extra(e,et,vec['extra'])}
    assert len({k for x in assets.values() for k in x['first_input_token_hashes']})==1
    result={}
    for p,rs in panels.items():
        units=[r['image'] for r in rs] if p=='official' else [r['pair'] for r in rs]
        cur={a:metrics[a][p] for a in ('r2','strict')};before={}
        for a in cur:
            before[a]={}
            for k,z in cur[a].items():
                av=[]
                for i,r in enumerate(rs):
                    got=[historical[s,a,p,r['image']]['metrics'][k] for s in 'ab'];u=np.nan if got[0] is None else np.mean(got)
                    av.append(u)
                before[a][k]=np.asarray(av)
            for i,r in enumerate(rs):
                rows.append(dict(arm=a,panel=p,image=r['image'],rgb=r['rgb_sha256'],metrics={k:float(v[i]) if np.isfinite(v[i]) else None for k,v in cur[a].items()}))
        def diff(a,b):return {k:a[k]-b[k] for k in a}
        sums={a:estimate(v,units,p=='extra164') for a,v in cur.items()}
        sums.update({a+'_original_mean':estimate(v,units,p=='extra164') for a,v in before.items()})
        delta=diff(cur['strict'],cur['r2'])
        sums['strict_minus_r2']=estimate(delta,units,p=='extra164')
        for a in cur:sums[a+'_minus_its_original_mean']=estimate(diff(cur[a],before[a]),units,p=='extra164')
        sums.update(images=len(rs),units=len(set(units)))
        result[p]=sums
    oz=result['official']['strict_minus_r2'];fz=result['first106']['strict_minus_r2'];ez=result['extra164']['strict_minus_r2']
    gate=dict(detail_lower_positive=fz['DE']['interval'][0]>0,formal_mR_nonnegative=oz['mR']['mean']>=0,
              formal_MRR_nonnegative=fz['mrr']['mean']>=0,expansion={k:ez[k]['mean']>=0 for k in ('DE','mR','mrr')})
    result.update(criteria=gate,advance=all(gate[k] for k in ('detail_lower_positive','formal_mR_nonnegative','formal_MRR_nonnegative')) and all(gate['expansion'].values()),
                  inference_models=2,fresh_predictions=748,ci_scope='sample images or natural pairs, no independent repetitions of merged models',calls=calls)
    dump(ROOT/'archives/index.json',assets);dump(ROOT/'results/合并策略单次检索.json',result)
    with gzip.open(ROOT/'results/逐图指标.jsonl.gz','wt',encoding='utf8') as f:
        for r in rows:f.write(json.dumps(r,ensure_ascii=False,allow_nan=False)+'\n')
if __name__=='__main__':
    torch.set_num_threads(1);main()
