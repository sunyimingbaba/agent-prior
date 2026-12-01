"""Measure the influence of CUP readout warm-up without repeating any generation."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

import score_fullstep as registered


def main(root):
    torch.set_num_threads(1)
    stage = root / 'evaluation/reader_check'
    metadata = registered.read(stage / 'replay.json')
    assert registered.sha(stage / 'features.pt') == metadata['features']
    reread = torch.load(stage / 'features.pt', weights_only=True, map_location='cpu')
    rows = registered.ref.load_rows()
    bank, ids, detail = registered.ref.text_bank(rows)
    historical = registered.read(root / 'evaluation/summary.json')['panels']
    decision = registered.read(root / 'evaluation/decision.json')
    training = registered.read(root / 'decode/training_decision.json')
    changed = {}
    ref = registered.ref
    ref.CONTRASTS = registered.CONTRASTS
    same = True
    for name, sl in registered.BOUNDS.items():
        vals = {k: ref.measure(ids[sl], bank, detail[sl], vec[sl]) for k, vec in reread.items()}
        for arm, choice in training['arms'].items():
            if not choice['accepted']:
                vals[arm] = vals['strict40']
        levels = ref.compare(rows[sl], vals)
        changed[name] = {arm: {k: v - historical[name]['levels'][arm][k] for k, v in ms.items()
                               if not np.isclose(v, historical[name]['levels'][arm][k], atol=1e-12, rtol=0)}
                         for arm, ms in levels['levels'].items()}
        if name=='200':
            gates = {}
            for arm in ('rank','joint'):
                delta = levels['contrasts'][arm+'-strict40']
                gates[arm] = bool(training['arms'][arm]['accepted'] and delta['mR']['mean']>1e-12
                                  and delta['DE']['mean']>=-1e-12)
                same &= gates[arm]==decision['criteria'][arm]['passed']
    registered.write(stage / 'metrics.json', dict(changed_levels=changed, promotion_preserved=same,
        warmed_200_gates=gates, archived_decision=registered.sha(root/'evaluation/decision.json'),
        replay_sha256=registered.sha(stage/'replay.json'), changed_feature_counts={a:v['changed'] for a,v in metadata['arms'].items()}))
    print(json.dumps(registered.read(stage/'metrics.json')))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--ownership', action='store_true')
    root = registered.ROOT
    main(root/'ownership' if p.parse_args().ownership else root)
