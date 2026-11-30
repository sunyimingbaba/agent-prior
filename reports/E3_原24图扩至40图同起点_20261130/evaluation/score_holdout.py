"""Score two 40-image policies and compare them to the matched 24-image reference policies."""
import gzip
import importlib.util
import json
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
REPORTS = ROOT.parent
OLD = REPORTS / 'E3_原24图单步细节保护_20261130'
spec = importlib.util.spec_from_file_location('reference_holdout', OLD/'evaluation/score.py')
ref = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ref)
read, sha = ref.read, ref.sha
PAIRS = [('new40', 'strict40'), ('strict40','strict24'), ('new40','new24'), ('new40','strict24'),
         ('new24','strict24')]


def compute():
    torch.set_num_threads(1)
    rows=ref.load_rows()
    bank,ids,hard=ref.text_bank(rows)
    files=read(ROOT/'inputs/manifest.json')['files']
    assert sha(ROOT/'inputs/roster.json')==files['roster.json']
    train=read(ROOT/'inputs/roster.json')['rows']
    alltrain=read(ROOT/'inputs/rows.json')
    assert len(train)==40 and len(alltrain)==216
    assert {r['rgb_sha256'] for r in alltrain}.isdisjoint(r['rgb_sha256'] for r in rows)
    panels={'176':slice(0,176),'24':slice(176,200),'200':slice(0,200)}
    vals={k:{} for k in panels}
    assets={}
    for n,folder in ((24,OLD),(40,ROOT)):
        ref.ROOT=folder
        for tag in ('strict','new'):
            arm=tag+str(n)
            v,proof=ref.features(tag,rows)
            if n==40:
                cp=completion(tag)
                assert cp['final']==proof['adapter'] and cp['steps']==40
                proof['training_completion']=sha(cp_path(tag))
                for panel in ref.PANELS:
                    folder=ROOT/'decode/outputs'/tag/panel
                    old=OLD/'decode/outputs/guard'/panel
                    check_interface(folder/'complete.json', old/'complete.json')
                    proof['panels'][panel]['archive']=check_archive(folder,int(panel))
            assets[arm]=proof
            for k,part in panels.items():
                vals[k][arm]=ref.measure(ids[part],bank,hard[part],v[part])
    ref.CONTRASTS=PAIRS
    result={k:ref.compare(rows[part],vals[k]) for k,part in panels.items()}
    old=read(OLD/'evaluation/results/summary.json')
    for label in panels:
        for tag in ('strict','new'):
            for metric,value in old['panels'][label]['levels'][tag].items():
                np.testing.assert_allclose(result[label]['levels'][tag+'24'][metric],value,atol=1e-12,rtol=0)
    out=HERE/'holdout';out.mkdir(exist_ok=True)
    data=out/'per_image.jsonl.gz'
    with gzip.open(data,'wt') as f:
        for k,part in panels.items():
            for i,r in enumerate(rows[part]):
                f.write(json.dumps(dict(panel=k,image=r['image'],rgb=r['rgb_sha256'],pair=r['pair'],
                    arms={a:{m:float(x[i]) for m,x in metrics.items()} for a,metrics in vals[k].items()}))+'\n')
    metadata=dict(panels=result,arms=assets,train=files['roster.json'],inputs={p:h for p,(_,h) in ref.PANELS.items()},
        two_implementations=True,reference_scorer=sha(OLD/'evaluation/score.py'),per_image=sha(data),scorer=sha(Path(__file__)))
    (out/'summary.json').write_text(json.dumps(metadata,indent=2)+'\n')


def check_archive(folder, n):
    proof=read(folder/'archive_index.json')
    cp=read(folder/'complete.json')
    assert proof['images']==n and proof['files']==n+2
    assert proof['features']==sha(folder/'features.pt')==cp['features']
    assert proof['completion']==sha(folder/'complete.json') and proof['adapter']==cp['adapter']
    assert proof['template']==cp['template'] and proof['first_input_token_hashes']=={
        '86854f7db13f34b84b5c7dc446d060f44c1c5b3c70b9b0f07153c65b32c87b95':n}
    return {'index':sha(folder/'archive_index.json'),'archive':proof['archive_sha256']}


def check_interface(actual, historical):
    now,old=read(actual),read(historical)
    for k in ('query','template','torch','cuda','device'):
        assert now[k]==old[k],k


def cp_path(tag):
    for base in (ROOT/'training_audit/models', ROOT/'models'):
        p=base/tag/'complete.json'
        if p.is_file():return p
    raise FileNotFoundError(f'{tag} training completion')


def completion(tag):
    cp=read(cp_path(tag))
    assert cp['initial']==read(ROOT/'inputs/manifest.json')['adapter']
    assert cp['lock']==sha(ROOT/'training_lock.json')
    return cp


if __name__=='__main__':
    compute()
