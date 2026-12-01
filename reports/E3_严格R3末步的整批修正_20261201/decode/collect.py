"""Fetch held-out assets through a one-command SSH helper and verify server archive hashes."""
import argparse
import base64
import hashlib
import io
import json
from pathlib import Path
import shlex
import subprocess
import sys
import tarfile

ROOT = Path(__file__).resolve().parents[1]
DECODER = ROOT / 'decode/run.py'
REMOTE = '/private/AGSE_E3_1_rebuild_20261112/strict_full40_20261201'
BASELINE = '9a9fbe8faf472d0091b14da48357daeebde07409a810b427eddf092a992fb266'
PANELS = {'110': 110, '66': 66, '24': 24}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        assert path.read_bytes() == data, path
        return
    tmp = path.with_suffix(path.suffix + '.part')
    tmp.write_bytes(data)
    tmp.replace(path)


def main(helper):
    def remote(cmd):
        return subprocess.check_output([sys.executable, helper, cmd])

    def bundle(directory, names):
        response = remote(f'cd {shlex.quote(directory)} && tar -czf - {shlex.join(names)} | base64 -w0')
        with tarfile.open(mode='r:gz', fileobj=io.BytesIO(base64.b64decode(response, validate=True))) as tar:
            assert set(tar.getnames()) == set(names) and len(tar.getnames()) == len(names)
            assert all(t.isfile() for t in tar)
            return {n: tar.extractfile(n).read() for n in names}

    decision_data = bundle(REMOTE, ['training_decision.json'])['training_decision.json']
    decision = json.loads(decision_data)
    assert decision['initial_sha256'] == BASELINE
    save(ROOT / 'decode/training_decision.json', decision_data)
    inputs, archives, models = {}, {}, {}
    for arm in ('rank', 'joint'):
        choice = decision['arms'][arm]
        adapter = choice['sha256']
        models[choice['adapter'] + '/adapter_model.safetensors'] = adapter
        folder = f'{REMOTE}/decode/runs/{arm}'
        target = ROOT / 'decode/outputs' / arm
        if not choice['accepted']:
            data = bundle(folder, ['reused.json'])['reused.json']
            assert json.loads(data) == dict(arm=arm, sha256=BASELINE, training_decision=sha(decision_data))
            assert choice['multiplier'] == 0 and adapter == BASELINE
            save(target / 'reused.json', data)
            inputs[arm] = dict(reused=True, adapter=adapter)
            continue
        names = ['complete.json', 'roster.json', 'inputs/manifest.json', 'inputs/server_lock.json']
        for panel in PANELS:
            names += [f'records/{arm}/{panel}/{n}' for n in ('complete.json', 'features.pt')]
        data = bundle(folder, names)
        proof, rows = [json.loads(data[n]) for n in ('complete.json', 'roster.json')]
        manifest, env = [json.loads(data['inputs/' + n]) for n in ('manifest.json', 'server_lock.json')]
        assert set(proof) == set(PANELS)
        assert manifest['training_decision'] == sha(decision_data) and manifest['panels'] == PANELS
        assert manifest['wrapper'] == sha(DECODER.read_bytes())
        assert manifest['policies'][arm]['adapter'] == adapter != BASELINE
        assert manifest['roster'] == sha(data['roster.json']) and env['manifest'] == sha(data['inputs/manifest.json'])
        assert set(env['arrows']) == {'train'} and all(r['split'] == 'train' for r in rows)
        for panel, count in PANELS.items():
            idx = proof[panel]
            subset = [r['image'] for r in rows if r['panel'] == panel]
            assert idx['images'] == len(subset) == count and idx['files'] == count + 2
            cpdata = data[f'records/{arm}/{panel}/complete.json']
            features = data[f'records/{arm}/{panel}/features.pt']
            cp = json.loads(cpdata)
            assert set(cp['images']) == set(subset) and len(subset) == len(set(subset))
            assert cp['lock'] == sha(data['inputs/server_lock.json']) and cp['adapter'] == idx['adapter'] == adapter
            assert idx['completion'] == sha(cpdata) and idx['features'] == cp['features'] == sha(features)
            assert idx['archive_path'] == f'{folder}/archives/{arm}_{panel}.tar.gz'
            archives[idx['archive_path']] = idx['archive_sha256']
            save(target / panel / 'complete.json', cpdata)
            save(target / panel / 'features.pt', features)
            save(target / panel / 'archive_index.json', (json.dumps(idx, indent=2) + '\n').encode())
        for key in names[:4]:
            save(target / key, data[key])
        inputs[arm] = dict(reused=False, adapter=adapter, roster=manifest['roster'], archives=proof)
    expected = dict(archives, **models)
    expected[f'{REMOTE}/training_decision.json'] = sha(decision_data)
    report = remote('sha256sum ' + shlex.join(expected)).decode().splitlines()
    assert {path: digest for digest, path in (line.split(maxsplit=1) for line in report)} == expected
    proof = dict(inputs=inputs, heldout_decodes=len(archives) // 3 * 200,
                 training_decision=sha(decision_data), remote_verified_sha256=expected)
    save(ROOT / 'decode/archive_manifest.json', (json.dumps(proof, indent=2) + '\n').encode())


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--helper', required=True, help='SSH helper accepting one shell command')
    p.add_argument('--ownership', action='store_true')
    args = p.parse_args()
    if args.ownership:
        ROOT = ROOT / 'ownership'
        REMOTE = '/private/AGSE_E3_1_rebuild_20261112/strict_full40_owner_20261201'
    main(args.helper)
