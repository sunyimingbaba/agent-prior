"""Score registered holdout panels and apply the 200-image promotion criterion."""
import argparse
import gzip
import json
from pathlib import Path
import sys

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT.parent / 'E3_40图双向排名与细节联合监督/evaluation'))
import score_joint as shared

ref = shared.ref
sha, read = shared.sha, shared.read
BOUNDS = {'176': slice(0, 176), '24': slice(176, 200), '200': slice(0, 200)}
CONTRASTS = [('rank', 'strict40'), ('joint', 'strict40'), ('joint', 'rank')]


def write(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2) + '\n')


def main():
    torch.set_num_threads(1)
    evidence = read(ROOT / 'decode/archive_manifest.json')
    train_file = ROOT / 'decode/training_decision.json'
    train = read(train_file)
    assert sha(train_file) == evidence['training_decision']
    rows = ref.load_rows()
    source, metadata, source_digest = shared.baseline.prior_outputs(shared.OLD, 'holdout')
    baseline = train['initial_sha256']
    assert baseline == metadata['arms']['strict40']['adapter'] == read(shared.OLD / 'models/strict/complete.json')['final']
    bounds = {p: {'strict40': shared.baseline.controls(rows[sl], source[p], metadata, p)['strict40']}
              for p, sl in BOUNDS.items()}
    texts = None
    ref.ROOT = ROOT
    for arm in ('rank', 'joint'):
        choice, assets = train['arms'][arm], evidence['inputs'][arm]
        assert choice['sha256'] == assets['adapter'] and choice['accepted'] != assets['reused']
        if assets['reused']:
            assert assets['adapter'] == baseline
            for values in bounds.values():
                values[arm] = values['strict40']
            continue
        if texts is None:
            texts = ref.text_bank(rows)
        bank, ids, detail = texts
        vectors, new_inputs = ref.features(arm, rows)
        assert new_inputs['adapter'] == assets['adapter']
        for panel in ('110', '66', '24'):
            stage = ROOT / 'decode/outputs' / arm / panel
            archive = shared.score_holdout.check_archive(stage, int(panel))
            assert archive['archive'] == assets['archives'][panel]['archive_sha256']
            shared.score_holdout.check_interface(stage / 'complete.json', shared.OLD / 'decode/outputs/strict' / panel / 'complete.json')
        for p, sl in BOUNDS.items():
            bounds[p][arm] = ref.measure(ids[sl], bank, detail[sl], vectors[sl])
    ref.CONTRASTS = CONTRASTS
    results = {p: ref.compare(rows[sl], bounds[p]) for p, sl in BOUNDS.items()}
    changes, gate = {}, {}
    for arm in ('rank', 'joint'):
        key = arm + '-strict40'
        p = results['200']
        change = {}
        for i, row in enumerate(rows):
            ds = [int(bounds['200'][arm][k][i]) - int(bounds['200']['strict40'][k][i]) for k in 'DE']
            if any(ds):
                change[row['image']] = dict(pair=row['pair'], rgb=row['rgb_sha256'],
                    wrong_to_right=[k for k, d in zip('DE', ds) if d > 0],
                    right_to_wrong=[k for k, d in zip('DE', ds) if d < 0])
        flips = p['question_flips'][key]['DE']
        gained, lost = flips['0_to_1'], flips['1_to_0']
        assert gained == sum(len(x['wrong_to_right']) for x in change.values())
        assert lost == sum(len(x['right_to_wrong']) for x in change.values())
        contrast = p['contrasts'][key]
        accepted = train['arms'][arm]['accepted']
        qualifies = bool(accepted and contrast['mR']['mean'] > 1e-12 and gained >= lost)
        gate[arm] = dict(training_accepted=accepted, passed=qualifies, mR=contrast['mR'],
                         DE=contrast['DE'], wrong_to_right=gained, right_to_wrong=lost, net_correct=gained-lost)
        changes[arm] = change
    raw = HERE / 'per_image.jsonl.gz'
    with gzip.GzipFile(filename=str(raw), mode='wb', mtime=0) as f:
        for p, sl in BOUNDS.items():
            for i, row in enumerate(rows[sl]):
                per_image = {a: {k: float(x[i]) for k, x in ds.items()} for a, ds in bounds[p].items()}
                line = dict(panel=p, image=row['image'], rgb=row['rgb_sha256'], pair=row['pair'], arms=per_image)
                f.write((json.dumps(line, allow_nan=False) + '\n').encode())
    write(HERE / 'detail_changes.json', changes)
    write(HERE / 'summary.json', dict(panels=results, baseline_summary=source_digest,
        bootstrap=dict(unit='natural image pair', draws=20000, seed=20261125, conditional_on='fixed gallery and seed A'),
        scorer=sha(Path(__file__)), per_image=sha(raw), detail_changes=sha(HERE / 'detail_changes.json'),
        archive_inputs=sha(ROOT / 'decode/archive_manifest.json'), training_decision=sha(train_file)))
    promoted = any(r['passed'] for r in gate.values())
    write(HERE / 'decision.json', dict(criteria=gate, pass_to_formal=promoted,
        formal_new_decodes=[a for a, r in gate.items() if promoted and r['training_accepted']],
        tolerance=1e-12, report=sha(HERE / 'summary.json'), protocol=sha(ROOT / '实验口径.md')))
    print(json.dumps(gate))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--ownership', action='store_true')
    if p.parse_args().ownership:
        ROOT = ROOT / 'ownership'
        HERE = ROOT / 'evaluation'
        HERE.mkdir(parents=True, exist_ok=True)
    main()
