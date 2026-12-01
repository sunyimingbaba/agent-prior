"""Collect verified features and indexes; rehash each original archive on the server."""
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

ROOT = Path(__file__).resolve().parents[1]
REMOTE = '/private/AGSE_E3_1_rebuild_20261112/paired_rank20_20261201'
SIZES = {'fit':40, '110':110, '66':66, '24':24}


def digest(value):
    return hashlib.sha256(value).hexdigest()


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        assert path.read_bytes() == data, path
        return
    pending = path.with_name(path.name + '.part')
    pending.write_bytes(data)
    pending.replace(path)


def remote(helper, command):
    result = subprocess.run([sys.executable, helper, command], capture_output=True, check=True)
    return result.stdout


def collect(arm, helper):
    run = f'{REMOTE}/decode/runs/a/{arm}'
    base = ROOT/'batch/a'
    outputs = base/'decode/outputs'/arm
    files = {'complete.json':outputs/'decoded.json','roster.json':outputs/'roster.json',
             'inputs/manifest.json':outputs/'manifest.json','inputs/server_lock.json':outputs/'server_lock.json'}
    for panel in SIZES:
        output = base/'fit/outputs'/arm if panel == 'fit' else outputs/panel
        for name in ('features.pt','complete.json'):
            files[f'records/{arm}/{panel}/{name}'] = output/name
        files[f'{panel}_archive.json'] = output/'archive_index.json'
    response = remote(helper, f'cd {run} && tar -czf - {shlex.join(files)} | base64 -w0')
    with tarfile.open(fileobj=io.BytesIO(base64.b64decode(response,validate=True)), mode='r:gz') as tar:
        assert len(tar.getnames()) == len(files) and set(tar.getnames()) == set(files)
        assert all(t.isfile() for t in tar)
        buffers = {src:tar.extractfile(src).read() for src in files}
    proof = json.loads(buffers['complete.json'])
    rows = json.loads(buffers['roster.json'])
    manifest = json.loads(buffers['inputs/manifest.json'])
    env = json.loads(buffers['inputs/server_lock.json'])
    assert set(proof) == set(SIZES) and manifest['panels'] == SIZES
    assert manifest['seed_base'] == 231000000 and manifest['arm'] == arm and manifest['batch'] == 'a'
    assert set(env['arrows']) == {'train'} and all(r['split']=='train' for r in rows)
    assert digest(buffers['inputs/manifest.json']) == env['manifest']
    assert digest(buffers['roster.json']) == manifest['roster']
    assert manifest['training_roster'] == digest((ROOT/'inputs/roster.json').read_bytes())
    assert manifest['training_pairs'] == digest((ROOT/'inputs/pairs.json').read_bytes())
    assert Counter(r['panel'] for r in rows) == SIZES
    assert len({r['rgb'] for r in rows}) == len({r['image'] for r in rows}) == 240
    archives = []
    for panel, size in SIZES.items():
        idx = proof[panel]
        cpfile = f'records/{arm}/{panel}/complete.json'
        cp = json.loads(buffers[cpfile])
        archive_name = f'{run}/archives/{arm}_{panel}.tar.gz'
        assert idx == json.loads(buffers[f'{panel}_archive.json']) and idx['archive_path'] == archive_name
        assert idx['images'] == size and idx['files'] == size+2 and idx['bytes'] > 0
        assert set(cp['images']) == {r['image'] for r in rows if r['panel']==panel}
        assert all(len(h)==64 for h in cp['images'].values())
        assert list(idx['first_input_token_hashes'].values()) == [size]
        assert cp['adapter'] == idx['adapter'] == manifest['policies'][arm]['adapter']
        assert cp['features'] == idx['features'] == digest(buffers[f'records/{arm}/{panel}/features.pt'])
        assert idx['completion'] == digest(buffers[cpfile]) and cp['lock'] == digest(buffers['inputs/server_lock.json'])
        archives.append(dict(arm=arm,panel=panel,images=size,files=idx['files'],bytes=idx['bytes'],
                             remote=archive_name,sha256=idx['archive_sha256'],adapter=idx['adapter'],
                             index=str(files[f'{panel}_archive.json'].relative_to(ROOT)),
                             index_sha256=digest(buffers[f'{panel}_archive.json'])))
    model = f'{REMOTE}/batches/a/models/{arm}'
    expected = {a['remote']:a['sha256'] for a in archives}
    expected.update({f'{model}/adapter/adapter_model.safetensors':manifest['policies'][arm]['adapter'],
                     f'{model}/complete.json':manifest['policies'][arm]['proof'],
                     f'{model}/steps.json':manifest['training_scores'],
                     f'{REMOTE}/training_lock.json':manifest['training_lock']})
    evidence = remote(helper,'sha256sum '+shlex.join(expected)).decode().splitlines()
    assert dict((f,h) for h,f in (line.split(maxsplit=1) for line in evidence)) == expected
    for src,dest in files.items():
        save(dest,buffers[src])
    for name in ('manifest.json','server_lock.json'):
        save(base/'fit/outputs'/arm/name,buffers['inputs/'+name])
    save(base/'decode'/f'index_{arm}.json',buffers['complete.json'])
    save(outputs/'verified_archives.json',(json.dumps(archives, indent=2)+'\n').encode())
    return archives


def pool():
    output = ROOT/'batch/a/decode/outputs'
    rows = (output/'rank/roster.json').read_bytes()
    assert (output/'pair/roster.json').read_bytes()==rows
    all_archives=[]
    initial,adapters=set(),set()
    for arm in ('rank','pair'):
        manifest=json.loads((output/arm/'manifest.json').read_bytes())
        initial.add(manifest['initial'])
        adapters.add(manifest['policies'][arm]['adapter'])
        all_archives += json.loads((output/arm/'verified_archives.json').read_bytes())
    assert initial=={'31d99b00278ea09070c564a3a6f6799d2bc72259378ff692b3e946318455990a'} and len(adapters)==2
    assert len(all_archives)==8 and sum(a['images'] for a in all_archives)==480
    obj=dict(panels=SIZES,arms=['rank','pair'],evaluation_decodes=480,remote_archives_rehashed=8,
             roster_sha256=digest(rows),initial=next(iter(initial)),archives=all_archives)
    save(ROOT/'decode/archive_manifest.json',(json.dumps(obj,indent=2)+'\n').encode())


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('arm',choices=['rank','pair','pool'])
    parser.add_argument('--helper',help='Python SSH wrapper taking one shell command')
    args=parser.parse_args()
    if args.arm=='pool':
        pool()
    else:
        if not args.helper:
            parser.error('--helper is required for collecting an arm')
        collect(args.arm,args.helper)
