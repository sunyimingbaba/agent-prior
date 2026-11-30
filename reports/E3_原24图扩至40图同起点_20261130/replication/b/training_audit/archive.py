"""Check complete model and trajectory artifacts, and inventory their persistent remote paths."""
import argparse
import hashlib
import json
from pathlib import Path


def read(p):
    return json.loads(p.read_bytes())


def sha(p):
    with p.open('rb') as stream:
        digest=hashlib.sha256()
        for block in iter(lambda:stream.read(4<<20),b''):
            digest.update(block)
        return digest.hexdigest()


def inventory(stage):
    data = {'remote_root':str(stage.resolve()), 'training_lock_sha256':sha(stage/'training_lock.json'),'arms':{}}
    for arm in ('strict','new'):
        directory=stage/'models'/arm
        c=read(directory/'complete.json')
        assert sha(directory/'adapter/adapter_model.safetensors')==c['final']
        assert sha(directory/'steps.json')==c['scores'] and c['lock']==data['training_lock_sha256']
        steps=read(directory/'steps.json')
        assert len(steps)==c['steps']==40
        for z in steps:
            trace=directory/'trajectories'/z['image']
            assert sha(Path(str(trace)+'.pt'))==z['trajectory'] and sha(Path(str(trace)+'.npy'))==z['projection']
        files={str(f.relative_to(stage)):{'bytes':f.stat().st_size,'sha256':sha(f)}
               for f in sorted(directory.rglob('*')) if f.is_file()}
        data['arms'][arm]=dict(initial=c['initial'],final=c['final'],all_files=files,
            matched_trajectory_steps=[z['step'] for z in steps if z['matched_trajectory_verified']],
            changed_steps=[z['step'] for z in steps if z['winner']!=z['strict_slot']],
            changed_scores_steps=[z['step'] for z in steps if z['reward']!=z['strict']])
    a,b=(data['arms'][x] for x in ('strict','new'))
    assert a['initial']==b['initial']
    return data


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('stage',type=Path)
    args=parser.parse_args()
    print(json.dumps(inventory(args.stage),indent=2))
