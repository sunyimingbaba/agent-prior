"""Collect compact records and verify each original archive on the school server."""
import argparse
import base64
from collections import Counter
import hashlib
import io
import json
from pathlib import Path
import shlex
import subprocess
import sys
import tarfile

HERE=Path(__file__).resolve().parent
HOLD=HERE.parent
BASE='/private/AGSE_E3_1_rebuild_20261112'
REMOTE=BASE+'/strict_centroid40_20261201'
FROZEN=BASE+'/strict_full40_20261201/feasibility/strict_centroids/holdout'


def sha(x):return hashlib.sha256(x).hexdigest()


def save(p,data):
    p.parent.mkdir(parents=True,exist_ok=True)
    if p.is_file():assert p.read_bytes()==data,p
    else:
        tmp=p.with_suffix(p.suffix+'.part');tmp.write_bytes(data);tmp.replace(p)


def main(helper):
    def remote(cmd):
        return subprocess.check_output([sys.executable,helper,cmd])
    def fetch(src,paths):
        raw=remote(f'cd {src} && tar -czf - {shlex.join(paths)} | base64 -w0')
        with tarfile.open(fileobj=io.BytesIO(base64.b64decode(raw,validate=True)),mode='r:gz') as t:
            assert len(t.getnames())==len(paths) and set(paths)==set(t.getnames()) and all(x.isfile() for x in t)
            return {p:t.extractfile(p).read() for p in paths}
    verified_data=fetch(REMOTE+'/decode',['verified.json'])['verified.json']
    verification=json.loads(verified_data)
    full=sha((HOLD/'frozen.pt').read_bytes());frozen=sha((HOLD/'frozen.json').read_bytes())
    fit=json.loads((HOLD/'frozen.json').read_bytes())
    frozen_roster={r['rgb'] for r in fit['sources']}
    adapter=fit['adapter']
    assert verification['frozen']==full and verification['frozen_json']==frozen and verification['strict_adapter']==adapter
    assert verification['identical_prefill_by_image']==200
    save(HERE/'assets/verified.json',verified_data)
    checks={FROZEN+'/frozen.pt':full,FROZEN+'/frozen.json':frozen,BASE+'/joint_extended40_20261130/models/strict/adapter/adapter_model.safetensors':adapter,
            REMOTE+'/decode/verified.json':sha(verified_data)}
    result={}
    roster=None
    for arm in ('rank','joint'):
        run=f'{REMOTE}/decode/runs/{arm}'
        dest=HERE/'assets'/arm
        files=['complete.json','routes.json','inputs/manifest.json','inputs/server_lock.json','strict_reuse_check.json','training_check.json','roster.json']
        panels={'110':110,'66':66,'24':24}
        for panel in panels:
            files.extend([f'records/{arm}/{panel}/{n}' for n in ['complete.json','features.pt','archive_index.json']])
        data=fetch(run,files)
        dec=json.loads(data['complete.json']);rows=json.loads(data['roster.json']);acts=json.loads(data['routes.json'])
        env=json.loads(data['inputs/server_lock.json']);manifest=json.loads(data['inputs/manifest.json'])
        assert set(env['arrows'])=={'train'} and manifest['adapter']==adapter and manifest['protocol']==fit['protocol']
        assert manifest['center_pt']==full and manifest['center_lock']==frozen and manifest['producer']==sha((HOLD/'decode/run.py').read_bytes())
        assert env['manifest']==sha(data['inputs/manifest.json']) and manifest['roster']==sha(data['roster.json'])
        assert len(rows)==len({r['image'] for r in rows})==len({r['rgb'] for r in rows})==200
        assert frozen_roster.isdisjoint(r['rgb'] for r in rows) and all(r['split']=='train' for r in rows)
        assert len(acts)==len(rows) and Counter(r['panel'] for r in rows)==panels and set(dec)==set(panels)
        by_name={r['image']:r for r in acts}
        assert len(by_name)==200
        assert roster in (None,rows);roster=rows
        checks[run+'/complete.json']=sha(data['complete.json']);checks[run+'/routes.json']=sha(data['routes.json'])
        for f in files[:7]:save(dest/f,data[f])
        result[arm]={}
        for panel,n in panels.items():
            folder=f'records/{arm}/{panel}'
            idx=json.loads(data[folder+'/archive_index.json'])
            cp=json.loads(data[folder+'/complete.json'])
            assert idx==dec[panel] and idx['adapter']==cp['adapter']==adapter
            assert cp['lock']==sha(data['inputs/server_lock.json'])
            assert idx['images']==n and idx['files']==n+2 and idx['archive_path']==f'{run}/archives/{arm}_{panel}.tar.gz'
            checks[idx['archive_path']]=idx['archive_sha256']
            assert idx['features']==cp['features']==sha(data[folder+'/features.pt']) and idx['completion']==sha(data[folder+'/complete.json'])
            selected=[r for r in rows if r['panel']==panel]
            assert set(cp['images'])=={r['image'] for r in selected}
            for r in selected:
                a=by_name[r['image']]
                assert a['rgb']==r['rgb'] and a['panel']==panel and a['archive_record_sha256']==cp['images'][r['image']]
                assert (a['score']>0)==a['route']['route_tool'] and a['route']['actual_first']==a['actions'][0][0]
            for fname in ('archive_index.json','complete.json','features.pt'):save(dest/panel/fname,data[folder+'/'+fname])
            result[arm][panel]=dict(features_sha256=idx['features'],archive=idx['archive_sha256'],images=n)
    hashed=remote('sha256sum '+shlex.join(checks)).decode().splitlines()
    assert {p:d for d,p in (line.split(maxsplit=1) for line in hashed)}==checks
    obj=dict(frozen_pt=full,frozen_json=frozen,adapter=adapter,unique_images=len(roster),new_image_decodes=len(roster)*2,
        arms=result,source_archive_checks=checks,same_prefill=200,route_disagreements=verification['disagreements'])
    save(HERE/'input_verification.json',(json.dumps(obj,indent=2)+'\n').encode())


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--helper',required=True);main(p.parse_args().helper)
