"""Independently replay the native CUP readout on archived priors after eight training-image calls."""
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

import torch

BASE = Path('/private/AGSE_E3_1_rebuild_20261112')
CANONICAL = BASE / 'image_only_pair_reward_20261128/image_only/code/predict.py'
STAGE = BASE / ('strict_full40_owner_20261201' if '--ownership' in sys.argv else 'strict_full40_20261201')
REFERENCE = BASE / 'greedy_margin40/decode/runs/a/margin'


def sha(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def read(p):
    return json.loads(p.read_bytes())


@torch.inference_mode()
def main():
    assert sha(CANONICAL) == '2d32151dbc390478854da283b1b46f5e3a094290abefac9b82dbef678de24237'
    spec = importlib.util.spec_from_file_location('greedy_decoder', CANONICAL)
    decoder = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(decoder)
    decoder.setup()
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.set_num_threads(2)
    native = decoder.reader()
    table = decoder.table('train')
    def one(folder, r, cp):
        f = folder / (r['image'] + '.pt')
        assert r['split'] == 'train' and sha(f) == cp['images'][r['image']]
        record = torch.load(f, map_location='cpu', weights_only=True)
        assert (record['image'], record['rgb'], record['adapter']) == (r['image'], r['rgb'], cp['adapter'])
        image = decoder.pixels(table, r)
        vector = native(decoder.TRANS(image)[None].cuda(), record['prior'].float()[None].cuda())[0].cpu()
        assert torch.isfinite(vector).all()
        return vector, float((vector - record['v']).abs().max())
    rows = read(REFERENCE / 'roster.json')
    fit = REFERENCE / 'records/margin/fit'
    cp = read(fit / 'complete.json')
    assert sha(fit / 'complete.json') == read(REFERENCE / 'fit_archive.json')['completion']
    warm = [one(fit, r, cp)[1] for r in [r for r in rows if r['panel'] == 'fit'][:8]]
    assert len(warm) == 8
    decision = read(STAGE / 'training_decision.json')
    paths = {'strict40': (BASE / 'joint_extended40_20261130/decode/runs/strict', 'strict')}
    paths.update({arm: (STAGE / 'decode/runs' / arm, arm) for arm, choice in decision['arms'].items() if choice['accepted']})
    vectors, metadata = {}, {}
    for arm, (folder, tag) in paths.items():
        blocks, diffs = [], {}
        for panel in ('110', '66', '24'):
            cp = read(folder / 'records' / tag / panel / 'complete.json')
            assert cp['adapter'] == (decision['initial_sha256'] if arm=='strict40' else decision['arms'][arm]['sha256'])
            assert sha(folder / 'records' / tag / panel / 'complete.json') == read(folder / 'complete.json')[panel]['completion']
            for r in [r for r in rows if r['panel']==panel]:
                v, err = one(folder / 'records' / tag / panel, r, cp)
                blocks.append(v)
                if err:
                    diffs[r['image']] = err
        vectors[arm] = torch.stack(blocks)
        assert vectors[arm].shape == (200, 768)
        metadata[arm] = dict(changed=len(diffs), differences=diffs)
    destination = STAGE / 'evaluation/reader_check'
    destination.mkdir(parents=True, exist_ok=True)
    torch.save(vectors, destination / 'features.pt')
    meta = dict(warmed_with_training_priors=warm, arms=metadata, features=sha(destination / 'features.pt'), reader=sha(CANONICAL))
    (destination / 'replay.json').write_text(json.dumps(meta, indent=2)+'\n')
    print(meta)


if __name__ == '__main__':
    main()
