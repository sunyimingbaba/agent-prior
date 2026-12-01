"""Decode one image-only prior per image, on the registered fit and holdout panels."""
from collections import Counter
from importlib.util import module_from_spec, spec_from_file_location
import hashlib
import inspect
from pathlib import Path
import sys
import textwrap


ROOT = Path(__file__).resolve().parent
EXPERIMENT = ROOT.parent
BASE = EXPERIMENT.parent
REFERENCE = BASE / 'greedy_margin40/decode/runs/a/margin'
ARCHIVER = BASE / 'joint_extended40_20261130/decode/run.py'
PANEL_SIZES = {'fit': 40, '110': 110, '66': 66, '24': 24}
TRAIN_HASH = '6cf8949caf0755c02096bc6fb2bcbab21ae6ae83ec1ffc5bf19d81947120c4f5'
START_HASH = '31d99b00278ea09070c564a3a6f6799d2bc72259378ff692b3e946318455990a'


def load_module(name, path):
    spec = spec_from_file_location(name, path)
    result = module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def main(arm):
    assert arm in {'rank', 'pair'} and EXPERIMENT.name == 'paired_rank20_20261201'
    assert hashlib.sha256(ARCHIVER.read_bytes()).hexdigest() == '5102a99d95a3a15fd91665ad2dd37a566ddad5bb60140c8ab4b0015a701554d6'
    prior = load_module('original_archive', ARCHIVER)
    read, sha, record = prior.read, prior.sha, prior.record
    historic = read(REFERENCE/'inputs/server_lock.json', 'bb796577784dd08b2a199e48db1364ce0b5d872150084e93bc0f821ac158618b')
    ref = read(REFERENCE/'inputs/manifest.json', historic['manifest'])
    rows = [r for r in read(REFERENCE/'roster.json', ref['roster']) if r['panel'] in PANEL_SIZES]
    assert Counter(r['panel'] for r in rows) == PANEL_SIZES
    assert len(rows) == len({r['rgb'] for r in rows}) == len({r['image'] for r in rows}) == 240
    assert all(r['split'] == 'train' for r in rows)
    train = read(EXPERIMENT/'inputs/roster.json', TRAIN_HASH)['rows']
    gallery = read(BASE/'greedy_joint_rank40/inputs/rows.json', 'e59254baf89c0693850dd80458e64d3a703a126151332fcd74845da5dd70d866')
    assert len(gallery) == 216
    assert {r['rgb'] for r in rows if r['panel'] != 'fit'}.isdisjoint(r['rgb_sha256'] for r in gallery)
    assert [(r['rgb'],r['image']) for r in rows if r['panel']=='fit'] == [(r['rgb_sha256'],r['image']) for r in train]
    feedback = read(REFERENCE/'feedback_verified.json', historic['feedback'])
    feedback['checks'] = {r['rgb']:feedback['checks'][r['rgb']] for r in rows}
    assert all(r['feedback'] == feedback['checks'][r['rgb']]['feedback'] for r in rows)
    model = EXPERIMENT/'batches/a/models'/arm
    cp = read(model/'complete.json')
    steps = read(model/'steps.json', cp['scores'])
    assert cp['arm'] == arm and cp['batch'] == 'a' and cp['seed_base'] == 231000000
    assert cp['steps'] == len(steps) == 20 and cp['images'] == len(train) == 40
    assert cp['train'] == TRAIN_HASH and cp['initial'] == START_HASH
    assert cp['lock'] == sha(EXPERIMENT/'training_lock.json')
    assert cp['calibration'] == sha(EXPERIMENT/'calibration.json')
    assert [s['step'] for s in steps] == list(range(1,21))
    assert [s['pair'] for s in steps] == list(dict.fromkeys(r['pair'] for r in train))
    groups = read(EXPERIMENT/'inputs/pairs.json')
    assert len(groups) == len(steps)
    assert sorted(m['index'] for s in steps for m in s['members']) == list(range(40))
    for s,group in zip(steps,groups):
        assert s['pair'] == group['pair']
        assert [{k:m[k] for k in ('image','index','side','rng')} for m in s['members']] == group['members']
        assert [m['side'] for m in s['members']] == [0,1]
        for m in s['members']:
            r = train[m['index']]
            assert (r['pair'],r['image'],r['rgb_sha256'],r['side']) == (s['pair'],m['image'],m['rgb'],m['side'])
    adapter = sha(model/'adapter/adapter_model.safetensors')
    assert cp['final'] == adapter
    run = ROOT/'runs/a'/arm
    record(run/'roster.json', rows)
    record(run/'feedback_verified.json', feedback)
    assert sha(prior.CANONICAL) == ref['decoder'] and ref['query'] == prior.QUERY
    lock = dict(query=prior.QUERY, policies={arm:dict(adapter=adapter,proof=sha(model/'complete.json'))},
                arm=arm,batch='a',seed_base=cp['seed_base'],training_lock=cp['lock'],training_scores=cp['scores'],
                training_roster=TRAIN_HASH,training_pairs=sha(EXPERIMENT/'inputs/pairs.json'),initial=START_HASH,
                roster=sha(run/'roster.json'),decoder=sha(prior.CANONICAL),wrapper=sha(Path(__file__)),
                score_inputs=ref['score_inputs'],panels=PANEL_SIZES)
    record(run/'inputs/manifest.json',lock)
    env = dict(historic,manifest=sha(run/'inputs/manifest.json'),feedback=sha(run/'feedback_verified.json'),
               arrows={'train':historic['arrows']['train']})
    record(run/'inputs/server_lock.json',env)
    decoder = load_module('fixed_greedy',prior.CANONICAL)
    for fn in (decoder.policy,decoder.greedy,decoder.reader,decoder.setup):
        assert sha(Path(inspect.getfile(fn))) == env['functions'][fn.__name__]
    assert sha(BASE/'source_transfer_2h_20261125/scratch/export/cup_native_trace.pt') == env['reader']
    assert sha(decoder.ASSETS/'ucm/ucm_caption_karpathy_label_train.arrow') == env['arrows']['train']
    decoder.ROOT = run
    decoder.weights = lambda _: model
    decoder.locked = lambda: (lock,rows)
    marker = 'for panel in ("official","extra"):'
    body = textwrap.dedent(inspect.getsource(decoder.generate))
    assert body.count(marker) == 1
    body = body.replace(marker,'for panel in ' + repr(tuple(PANEL_SIZES)) + ':')
    exec(compile(body,str(prior.CANONICAL),'exec'),decoder.__dict__)
    if not (run/'complete.json').is_file():
        decoder.generate(arm)
    prior.ROOT,prior.PANELS = run,PANEL_SIZES
    report = {}
    for panel in PANEL_SIZES:
        selected = [r for r in rows if r['panel']==panel]
        report[panel] = prior.verify_and_archive(run,arm,panel,selected,adapter,sha(run/'inputs/server_lock.json'))
        record(run/f'{panel}_archive.json',report[panel])
    record(run/'complete.json',report)


if __name__ == '__main__':
    main(sys.argv[1])
