"""Reproduce the pool reader's outputs on each archived on-policy training trajectory."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
BASE = ROOT.parents[1]
POOL = BASE / 'aftertool_joint_pool_20261127/scoring'
STAGE = BASE / 'image_only_pair_reward_20261128/first_round'
sys.path.insert(0, str(POOL / 'code'))
from pool_reader import Reader, read, sha

@torch.inference_mode()
def main():
    scripted = sha(Path(__file__))
    lock = read(STAGE / 'inputs/train_lock.json')
    assert all(sha(STAGE / k) == h for k,h in lock['files'].items())
    pool_lock = read(BASE / 'image_only_candidates_20261130/lock.json')
    assert sha(POOL / 'code/pool_reader.py') == pool_lock['reader']
    reader = Reader()
    assert torch.get_num_threads() == 4
    roster = read(STAGE / 'inputs/roster.json')['rows']
    assert len(roster) == 24 and len({r['rgb_sha256'] for r in roster}) == 24
    assert all(r['split'] == 'train' for r in roster)
    digest = {'projection_script':scripted, 'pool_reader':pool_lock['reader'],
              'original_roster':lock['roster'], 'training_lock':sha(STAGE / 'inputs/train_lock.json'),
              'frozen_reader_manifest':sha(POOL / 'inputs/manifest.json'), 'arms':{}}
    for origin in ('a','b'):
        arm = STAGE / 'models' / (origin + '_strict')
        cp = read(arm / 'complete.json')
        assert cp['lock'] == digest['training_lock'] and cp['initial'] == lock['starts'][origin]
        assert cp['scores'] == sha(arm / 'steps.json')
        steps = read(arm / 'steps.json')
        assert len(steps) == len(roster)
        visual, records = [], {}
        for step,row in zip(steps,roster):
            name = row['image']
            case = reader.rows[name]
            assert (name, row['row'], row['rgb_sha256']) == (step['image'],step['row'],case['rgb_sha256'])
            file = arm / 'trajectories' / (name+'.pt')
            assert sha(file) == step['trajectory']
            records[name] = step['trajectory']
            raw = torch.load(file, map_location='cpu', weights_only=True)
            assert raw['query'] == step['query'] == lock['query']
            assert (raw['step'],raw['image'],raw['reference'],raw['rng']) == (step['step'],name,step['context'],step['seed'])
            states = raw['terminal_hidden']
            capture = {}
            project = reader.native.img_embeds
            def reader_vectors(*args, **kwargs):
                result = project(*args, **kwargs)
                capture[kwargs['agent_hidden'].float().contiguous().numpy().tobytes()] = result['image_feats'][0]
                return result
            reader.native.img_embeds = reader_vectors
            try:
                result = reader.score(name, states)
            finally:
                reader.native.img_embeds = project
            vectors = torch.stack([capture[s.float().contiguous().numpy().tobytes()] for s in states])
            assert tuple(vectors.shape) == (8,768) and torch.isfinite(vectors).all()
            items = result['items']
            for key, logkey in [('hard_margins','hard'),('rank','proxy_rank'),('margin','native_margin'),
                                ('other_caption_rr','other_caption_rr')]:
                np.testing.assert_array_equal([i[key] for i in items],step[logkey])
            np.testing.assert_array_equal(result['r2'],step['retrieval'])
            visual.append(vectors.numpy())
        output = ROOT / (origin+'.npz')
        np.savez(output,images=np.array([r['image'] for r in roster]),visual=np.stack(visual))
        digest['arms'][origin] = dict(steps=cp['scores'],complete=sha(arm/'complete.json'),trajectories=records,
                                     features=sha(output),initial=cp['initial'])
        print(origin, '24 exact historical reader matches',flush=True)
    (ROOT/'projection.json').write_text(json.dumps(digest,ensure_ascii=False,indent=2)+'\n')

if __name__ == '__main__':
    main()
