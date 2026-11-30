"""Verify the reported point estimates and paired intervals directly from per-image scores."""
import hashlib,json
from pathlib import Path
from collections import defaultdict
import numpy as np
ROOT=Path(__file__).resolve().parent
read=lambda p:json.loads(p.read_bytes())
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    total=read(ROOT/'results/summary.json')
    p=ROOT/'results/per_image.json'
    assert sha(p)==total['per_image'] and total['lock']==sha(ROOT/'lock.json')
    by=defaultdict(lambda:defaultdict(lambda:defaultdict(dict)))
    for r in read(p):
        slot=by[r['panel']][r['pair']][r['arm']]
        assert r['image'] not in slot;slot[r['image']]=r
    check={}
    for tag,group in by.items():
        builds=defaultdict(lambda:defaultdict(list));n=len(group)
        for pair,arms in sorted(group.items()):
            for arm,rows in arms.items():
                assert len(rows)==2
                for lab,offset in [('DE',4),('FG',8)]:
                    i2t=[];t2i=[]
                    for ref,other in (list(rows.values()),list(rows.values())[::-1]):
                        a,b=ref['raw_scores'],other['raw_scores']
                        i2t.append(sum(a[k]>a[k+1] for k in [offset,offset+2])/2)
                        t2i.append(sum(float(a[k]>b[k+1])+.5*(a[k]==b[k+1]) for k in [offset,offset+2])/2)
                    builds[arm][lab+'_I2T'].append(np.mean(i2t));builds[arm][lab+'_T2I'].append(np.mean(t2i))
                builds[arm]['MRR'].append(np.mean([np.mean(r['other_rr']) for r in rows.values()]))
        draws=np.random.default_rng(281128).multinomial(n,[1/n]*n,size=20000)
        for arm in ['plain','opposite','correct']:
            for metric,v in builds[arm].items():
                def compare(xs,entry):
                    ex=[np.mean(xs),*np.quantile((draws*xs).sum(1)/n,[.025,.975])]
                    np.testing.assert_allclose(ex,[entry['mean'],*entry['ci']],rtol=0,atol=1.e-13)
                compare(v,total['panels'][tag]['levels'][arm][metric])
                if arm!='correct':compare(np.asarray(builds['correct'][metric])-v,total['panels'][tag]['correct_minus'][arm][metric])
        check[tag]={'pairs':n,'images':2*n,'estimates':25}
    out={'summary_sha256':sha(ROOT/'results/summary.json'),'per_image_sha256':sha(p),'checks':check}
    (ROOT/'results/统计复核.json').write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n')
if __name__=='__main__':main()
