"""Check the two images of every opposite-detail pair on the same frozen text directions."""
from collections import defaultdict
from pathlib import Path
import argparse
import hashlib
import json
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT.parent
OLD = REPORTS/'E3_原24图扩至40图同起点_20261130'
sys.path.insert(0,str(REPORTS/'E3_双收益24图同起点单次生成_20261130/evaluation'))
import score_official


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def axes():
    panels, (ids, _, _, hard) = score_official.inputs()
    training=read(OLD/'inputs/roster.json')['rows']
    manifest=read(OLD/'inputs/manifest.json')
    assert sha(OLD/'inputs/roster.json')==manifest['files']['roster.json']
    vectors={}
    for filename,expected in manifest['original_sources'].items():
        if not filename.endswith('/vectors.pt'):
            continue
        file=REPORTS/filename
        assert sha(file)==expected
        vectors.update(torch.load(file,weights_only=True,map_location='cpu'))
    train_axes={}
    for row in training:
        train_axes[row['image']]=vectors[row['image']][:4].double().numpy().reshape(2,2,-1)
    formal_axes={}
    for row in panels['first106']:
        name=row['image']
        pairs=[hard['maps']['primary'][name][k] for k in 'DE']
        assert all([hard['text'][i] for i in pair]==row[k] for pair,k in zip(pairs,'DE',strict=True))
        formal_axes[name]=hard['hard'][torch.as_tensor(pairs,dtype=torch.long)].double().numpy()
    assert len(ids)==210 and len(formal_axes)==106 and len(train_axes)==40
    return {'formal':(panels['first106'],formal_axes,'DE'),'fit':(training,train_axes,'AB')}


def pair_scores(data, file, covered):
    rows,axes,wordings=data
    cp=read(file.parent/'complete.json')
    assert sha(file)==cp['features']
    blob=torch.load(file,map_location='cpu',weights_only=True)
    assert blob['features'].shape==(len(blob['images']),768) and blob['adapter']==cp['adapter']
    image_vec=dict(zip(blob['images'],blob['features'].double().numpy(),strict=True))
    group=defaultdict(list)
    for row in rows:
        group[row['pair']].append(row)
    out={}
    for key,members in sorted(group.items()):
        left,right=sorted(members,key=lambda r:r['side'])
        assert left['side']==0 and right['side']==1 and left['attribute']==right['attribute']
        for k in wordings:
            assert left[k]==right[k][::-1]
        l,r=left['image'],right['image']
        np.testing.assert_array_equal(axes[l],axes[r][:,::-1,:])
        d0=axes[l][:,0,:]-axes[l][:,1,:]
        s0=d0@image_vec[l]
        s1=-d0@image_vec[r]
        out[key]={'attribute':left['attribute'],'covered':left['attribute'] in covered,
                  'question_accuracy':((s0>0).astype(float)+(s1>0))/2,
                  'both_images_correct':(s0>0)&(s1>0),
                  'assignment_correct':(s0+s1)>0,
                  'margin':(s0+s1)/2,
                  'loss':(np.logaddexp(0,-s0/.02)+np.logaddexp(0,-s1/.02))/2}
    return out


def reduce_groups(groups):
    result={}
    for tag in ('all','seen_attribute','unseen_attribute'):
        cols=[row for row in groups.values() if tag=='all' or row['covered']==(tag=='seen_attribute')]
        if cols:
            result[tag]={'pairs':len(cols),'images':2*len(cols),'worded_pairs':2*len(cols)}
            for k in ('question_accuracy','both_images_correct','assignment_correct','margin','loss'):
                result[tag][k]=float(np.mean([r[k] for r in cols]))
    return result


def feature_files(batch, panel):
    base=OLD if batch=='a' else OLD/'replication'/batch
    current=ROOT/'batch'/batch
    if panel=='fit':
        return {'new':current/'fit/outputs/new_baseline/features.pt','margin':current/'fit/outputs/margin/features.pt'}
    return {'strict':base/'formal/outputs/strict/features.pt','new':base/'formal/outputs/new/features.pt',
            'margin':current/'formal/outputs/margin/features.pt'}


def compare(data, rhs):
    keys=list(data)
    assert keys==list(rhs)
    differences={}
    for k in keys:
        d=data[k];r=rhs[k];row={}
        for key in d:
            if key in ('attribute','covered'):
                assert d[key]==r[key]
                row[key]=d[key]
            else:row[key]=np.asarray(d[key],float)-r[key]
        differences[k]=row
    return reduce_groups(differences)


def main(check_baselines=False):
    sets=axes()
    covered={r['attribute'] for r in sets['fit'][0]}
    output={'batches':{},'features':{}}
    for b in 'abc':
        output['batches'][b]={}
        for label,rows in sets.items():
            if check_baselines and label=='fit':continue
            results={};summary={}
            for tag,f in feature_files(b,label).items():
                if check_baselines and tag=='margin':continue
                results[tag]=pair_scores(rows,f,covered)
                summary[tag]=reduce_groups(results[tag])
                output['features'][str(f.relative_to(REPORTS))]=sha(f)
                if label=='formal' and tag in ('strict','new'):
                    base=OLD if b=='a' else OLD/'replication'/b
                    official=read(base/'evaluation/formal/summary.json')
                    expected=official['panels']['first106']['levels'][tag+'40']['DE']
                    np.testing.assert_allclose(summary[tag]['all']['question_accuracy'],expected,atol=1e-12,rtol=0)
            if not check_baselines:
                for ref in results:
                    if ref!='margin':summary['margin-'+ref]=compare(results['margin'],results[ref])
            output['batches'][b][label]=summary
    if check_baselines:
        print('Historical D/E and all 53 crossed text pairs verified for 6 models.')
        return
    pooled={}
    for panel,summary in output['batches']['a'].items():
        pooled[panel]={}
        for which,group in summary.items():
            pooled[panel][which]={}
            for groupname,items in group.items():
                pooled[panel][which][groupname]={k:float(np.mean(
                    [output['batches'][b][panel][which][groupname][k] for b in 'abc'])) for k in items}
    output['pooled']=pooled
    target=Path(__file__).parent/'summary.json'
    target.write_text(json.dumps(output,ensure_ascii=False,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--check-baselines',action='store_true')
    main(parser.parse_args().check_baselines)
