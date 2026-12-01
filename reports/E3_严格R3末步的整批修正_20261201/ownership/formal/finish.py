"""Collect promoted formal decodes and compare each to its matched strict R3 endpoint."""
import argparse
import base64
import gzip
import io
import json
from pathlib import Path
import shlex
import subprocess
import sys
import tarfile

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT.parent / 'evaluation'))
import score_fullstep as holdout

shared, read, sha = holdout.shared, holdout.read, holdout.sha
REMOTE = '/private/AGSE_E3_1_rebuild_20261112/strict_full40_owner_20261201'


def collect(arm, expected, helper):
    def remote(cmd):
        return subprocess.check_output([sys.executable, helper, cmd])
    run = f'{REMOTE}/formal/runs/{arm}'
    src = f'records/{arm}/official'
    members = {'complete.json': 'decoded.json', 'roster.json': 'roster.json', 'inputs/manifest.json':'manifest.json',
               'inputs/server_lock.json':'server_lock.json', f'{src}/complete.json':'complete.json',
               f'{src}/features.pt':'features.pt'}
    body = remote(f'cd {run} && tar -czf - {shlex.join(members)} | base64 -w0')
    dest = HERE / 'outputs' / arm
    dest.mkdir(parents=True, exist_ok=True)
    with tarfile.open(mode='r:gz', fileobj=io.BytesIO(base64.b64decode(body, validate=True))) as t:
        assert set(members) == set(t.getnames()) and len(t.getnames())==len(members) and all(p.isfile() for p in t)
        for p,name in members.items():
            data=t.extractfile(p).read()
            target=dest/name
            assert not target.exists() or target.read_bytes()==data
            target.write_bytes(data)
    idx=read(dest/'decoded.json')['official']
    cp=read(dest/'complete.json')
    manifest=read(dest/'manifest.json')
    assert sha(dest/'features.pt')==idx['features']==cp['features']
    assert idx['adapter']==cp['adapter']==expected==manifest['policies'][arm]['adapter']
    assert cp['lock']==sha(dest/'server_lock.json') and read(dest/'server_lock.json')['manifest']==sha(dest/'manifest.json')
    assert manifest['heldout_decision']==sha(ROOT/'evaluation/decision.json') and manifest['training_decision']==sha(ROOT/'decode/training_decision.json')
    assert manifest['wrapper']==sha(HERE/'run.py') and manifest['roster']==sha(dest/'roster.json')
    assert idx['archive_path']==f'{run}/archives/{arm}_official.tar.gz'
    expected_remote={idx['archive_path']:idx['archive_sha256'],f'{REMOTE}/batches/a/models/{arm}/adapter/adapter_model.safetensors':expected,
                     f'{REMOTE}/training_decision.json':manifest['training_decision'],f'{REMOTE}/evaluation/decision.json':manifest['heldout_decision']}
    checked=remote('sha256sum '+shlex.join(expected_remote)).decode().splitlines()
    assert dict((n,d) for d,n in (s.split(maxsplit=1) for s in checked))==expected_remote
    holdout.write(dest/'archive_index.json',idx)
    proof=shared.score_holdout.check_archive(dest,210)
    shared.score_holdout.check_interface(dest/'complete.json',shared.OLD/'formal/outputs/strict/complete.json')
    return torch.load(dest/'features.pt', map_location='cpu',weights_only=True),proof


def main(helper):
    torch.set_num_threads(1)
    gate=read(ROOT/'evaluation/decision.json')
    training=read(ROOT/'decode/training_decision.json')
    assert gate['pass_to_formal']
    panels,assets=shared.score_formal.checked_rows()
    old,meta,digest=shared.baseline.prior_outputs(shared.OLD,'formal')
    assert meta['assets']['strict40']['adapter']==training['initial_sha256']
    vals={n:{'strict40':shared.baseline.controls(rows,old[n],meta,n)['strict40']} for n,rows in panels.items()}
    proofs={}
    for arm, choice in training['arms'].items():
        if not choice['accepted']:
            for v in vals.values():v[arm]=v['strict40']
            proofs[arm]=dict(reused=training['initial_sha256'])
            continue
        assert arm in gate['formal_new_decodes']
        rec,proofs[arm]=collect(arm,choice['sha256'],helper)
        assert rec['images']==[r['image'] for r in panels['official']] and rec['adapter']==choice['sha256']
        vec=rec['features'];assert vec.shape==(210,768) and torch.isfinite(vec).all()
        new=shared.score_formal.official.measure(vec,panels,assets)
        cross=shared.score_formal.independent_scores(vec,panels,assets)
        for p,ms in new.items():
            for k,x in ms.items():np.testing.assert_allclose(x,cross[p][k],rtol=0,atol=1e-12)
            vals[p][arm]=ms
    shared.baseline.COMPARE=holdout.CONTRASTS
    measured={p:shared.baseline.describe(rows,vals[p],p) for p,rows in panels.items()}
    raw=HERE/'per_image.jsonl.gz'
    with gzip.GzipFile(filename=str(raw),mode='wb',mtime=0) as handle:
        for p,rows in panels.items():
            for i,row in enumerate(rows):
                v={a:{k:float(x[i]) for k,x in ms.items()} for a,ms in vals[p].items()}
                handle.write((json.dumps(dict(panel=p,image=row['image'],rgb=row['rgb_sha256'],pair=row.get('pair'),arms=v),allow_nan=False)+'\n').encode())
    holdout.write(HERE/'summary.json',dict(panels=measured,inputs=proofs,baseline_summary=digest,
          per_image=sha(raw),holdout_gate=sha(ROOT/'evaluation/decision.json'),scorer=sha(Path(__file__)),
          official_images=210,native_caption_instances=1050,detail_images=106,detail_questions=212))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--helper',required=True)
    main(p.parse_args().helper)
