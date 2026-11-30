"""Use the original frozen reader, unique non-caption-1 tokens and natural-pair contrasts."""
import sys,time
from collections import defaultdict
import numpy as np
import torch
from shared_control import *
sys.path.insert(0,str(BASE/'aftertool_joint_pool_20261127/scoring/code'))
import pool_reader
ARMS=('plain','correct','opposite')
def evaluate(est, draws):return {'mean':float(est.mean()),'ci':np.quantile(draws@est/len(est),[.025,.975]).tolist()}
def reciprocal(s,against):
    greater=int((against>s).sum()); equal=int((against==s).sum())
    return float(np.mean(1/np.arange(greater+1,greater+equal+2)))
@torch.inference_mode()
def main():
    lock,prior=locked();assert sha(Path(pool_reader.__file__))==prior['reader']
    bank=pool_reader.load(BASE/'relation_candidates_20261120/native/features.pt');tok=bank['tokens']
    panels={};per=[];receipts={}
    for tag,folder in PANELS.items():
        pool_reader.SCORING=folder;reader=pool_reader.Reader()
        balances=defaultdict(list); parity=[]; hashes={};alt_counts=[]; exact_drops=0
        for row in read(folder/'inputs/rows.json'):
            image=row['image'];source=STAGE/'records'/tag/(image+'.pt')
            while not source.is_file():time.sleep(1)
            z=torch.load(source,weights_only=True);hashes[image]=sha(source)
            assert (z['lock'],z['image'],z['rgb'],z['query'])==(sha(STAGE/'lock.json'),image,row['rgb_sha256'],QUERY)
            orig=CAND/'records'/tag/(image+'.pt')
            pixels=reader.native.preprocess(reader.rgb(reader.images,row))[None]
            hard=reader.hard[image].double()
            assert hard.shape==(12,768) and not any(torch.equal(x,y) for x in hard[:2] for y in hard[4:])
            def project(st):
                return reader.native.img_embeds(pixels,agent_hidden=st.float()[None])['image_feats'][0].double()
            alt=[];pos=row['native_ids'];excluded=set(pos)
            for i in row['alt_ids']:
                if torch.equal(tok[i],tok[pos[0]]) or any(torch.equal(tok[i],tok[j]) for j in alt):exact_drops+=1
                else:alt.append(i)
            assert alt
            alt_counts.append(len(alt));neg=(~reader.even).copy();neg[list(excluded)]=False
            mask=torch.from_numpy(neg);info={}
            for arm,st in zip(ARMS,z['hidden']):
                v=project(st);alltext=reader.features@v; ranks=[reciprocal(alltext[i],alltext[mask]) for i in alt]
                info[arm]=dict(scores=(hard@v).tolist(),rr=ranks)
            if z['parity']:
                assert z['parity']['actual_record']==sha(orig)
                raw=torch.load(orig,weights_only=True);ref=raw['terminal_hidden']; equal_signs=0;total=0;max_error=0.
                for st,truth in zip(z['replay'],ref):
                    x=hard@project(st);y=hard@project(truth)
                    signs=lambda a: a[4::2]>a[5::2]
                    equal_signs+=int((signs(x)==signs(y)).sum());total+=4
                    max_error=max(max_error,float((x-y).abs().max()))
                parity.append(dict(image=image,**z['parity'],same_DE_FG=equal_signs,decisions=total,max_hard_score_error=max_error))
            balances[row['pair']].append(dict(image=image,side=row['side'],arms=info))
        complete=STAGE/'records'/tag/'complete.json'
        while not complete.exists():time.sleep(1)
        assert read(complete)['files']==hashes
        assert len(parity)==3 and sum(r['decisions'] for r in parity)==96
        n=len(balances);assert n==int(tag)//2
        pairs={arm:defaultdict(list) for arm in ARMS}
        for pair,group in sorted(balances.items()):
            assert sorted(x['side'] for x in group)==[0,1]
            for arm in ARMS:
                units=defaultdict(list)
                for i,r in enumerate(group):
                    a=np.array(r['arms'][arm]['scores']);b=np.array(group[1-i]['arms'][arm]['scores'])
                    rowvals={'MRR':float(np.mean(r['arms'][arm]['rr']))}
                    for key,start in [('DE',4),('FG',8)]:
                        ix=np.array([start,start+2])
                        rowvals[key+'_I2T']=float(np.mean(a[ix]>a[ix+1]))
                        d=a[ix]-b[ix+1]
                        rowvals[key+'_T2I']=float(np.mean((d>0)+.5*(d==0)))
                    for k,v in rowvals.items():units[k].append(v)
                    per.append(dict(panel=tag,pair=pair,image=r['image'],arm=arm,metrics=rowvals,
                                    raw_scores=a.tolist(),other_rr=r['arms'][arm]['rr']))
                for k,v in units.items():pairs[arm][k].append(np.mean(v))
        draws=np.random.default_rng(281128).multinomial(n,[1/n]*n,size=20000)
        levels={arm:{k:evaluate(np.array(v),draws) for k,v in a.items()} for arm,a in pairs.items()}
        deltas={arm:{k:evaluate(np.array(v)-pairs[arm][k],draws) for k,v in pairs['correct'].items()} for arm in ('plain','opposite')}
        panels[tag]=dict(images=2*n,pairs=n,levels=levels,correct_minus=deltas,parity=parity,
                         alternative_counts=alt_counts,extra_duplicate_ids_removed=exact_drops,records=sha(complete))
        print(tag,'scored',flush=True)
    checks={}
    for t,p in panels.items():
        d=p['correct_minus']
        checks[t+'_detail_lower']=d['opposite']['DE_I2T']['ci'][0]>0
        checks[t+'_fg_positive']=d['opposite']['FG_I2T']['mean']>0
        checks[t+'_other_nonnegative']=d['plain']['MRR']['mean']>=0
    save(STAGE/'results/per_image.json',per)
    save(STAGE/'results/summary.json',dict(panels=panels,checks=checks,advance=all(checks.values()),lock=sha(STAGE/'lock.json'),
                                         per_image=sha(STAGE/'results/per_image.json')))
if __name__=='__main__':main()
