"""Run the registered single greedy inference once per training-side holdout image."""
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
PANELS = {'110': 110, '66': 66, '24': 24}
START = '9a9fbe8faf472d0091b14da48357daeebde07409a810b427eddf092a992fb266'
HISTORIC = 'bb796577784dd08b2a199e48db1364ce0b5d872150084e93bc0f821ac158618b'


def module(name, path):
    spec = spec_from_file_location(name, path)
    obj = module_from_spec(spec)
    spec.loader.exec_module(obj)
    return obj


def main(arm, seed):
    global EXPERIMENT, START
    global PANELS, ROOT, REFERENCE, HISTORIC
    assert seed in ('b','c')
    stage = 'official'
    ORIGINAL=BASE / f'joint_extended40_{seed}_20261130'
    EXPERIMENT=EXPERIMENT/'replication'/seed
    START={
        'b':'33893f9943158d6058572cee2cdd37b5b2ccc0cc236aa0fc3ffb0aaf46fb06db',
        'c':'5e8fef4120292cfbaf455dfa87aaa1a136531d5d921986a49298bf30dfca651a'}[seed]
    ROOT = EXPERIMENT / stage
    if stage == 'official':
        PANELS = {'official': 210}
        ROOT = EXPERIMENT / 'official'
        REFERENCE = ORIGINAL/'decode/runs/strict'
        HISTORIC = {'b':'d04cd9ad5aacd940d6afe5189caaf822962d9b39e58ff903232010aa2e78840c',
                    'c':'ee93891bbadc8f00c5dba9a12f91d49ef92e3b529bbac43f74ec834157cb9f66'}[seed]
    assert stage in ('holdout', 'official')
    assert arm in ('rank', 'joint') and EXPERIMENT.name == seed
    assert (EXPERIMENT / 'training.done').exists()
    assert hashlib.sha256(ARCHIVER.read_bytes()).hexdigest() == '5102a99d95a3a15fd91665ad2dd37a566ddad5bb60140c8ab4b0015a701554d6'
    archives = module('archive_tools', ARCHIVER)
    read, sha, record = archives.read, archives.sha, archives.record
    decision_file = EXPERIMENT / 'training_decision.json'
    decision = read(decision_file)
    choice = decision['arms'][arm]
    assert decision['initial_sha256'] == START
    assert read(ORIGINAL/'models/strict/complete.json')['final'] == START
    adapter = Path(choice['adapter'])
    assert choice['sha256'] == sha(adapter / 'adapter_model.safetensors')
    run = ROOT / 'runs' / arm
    if not choice['accepted']:
        assert choice['sha256'] == START and choice['multiplier'] == 0
        record(run / 'reused.json', dict(arm=arm, sha256=START, training_decision=sha(decision_file)))
        return
    assert choice['sha256'] != START and choice['multiplier'] in (2, 1, .5)
    assert adapter == EXPERIMENT / 'models' / arm / 'adapter'
    historic = read(REFERENCE / 'inputs/server_lock.json', HISTORIC)
    original = read(REFERENCE / 'inputs/manifest.json', historic['manifest'])
    rows = [r for r in read(REFERENCE / 'roster.json', original['roster']) if r['panel'] in PANELS]
    assert Counter(r['panel'] for r in rows) == PANELS
    split = 'test' if stage == 'official' else 'train'
    assert all(r['split'] == split for r in rows)
    assert len(rows) == len({r['image'] for r in rows}) == len({r['rgb'] for r in rows}) == sum(PANELS.values())
    gallery = read(BASE / 'greedy_joint_rank40/inputs/rows.json',
                   'e59254baf89c0693850dd80458e64d3a703a126151332fcd74845da5dd70d866')
    assert len(gallery) == 216 and {r['rgb'] for r in rows}.isdisjoint(r['rgb_sha256'] for r in gallery)
    feedback = read(REFERENCE / 'feedback_verified.json', historic['feedback'])
    feedback['checks'] = {r['rgb']: feedback['checks'][r['rgb']] for r in rows}
    assert all(r['feedback'] == feedback['checks'][r['rgb']]['feedback'] for r in rows)
    record(run / 'roster.json', rows)
    record(run / 'feedback_verified.json', feedback)
    assert sha(archives.CANONICAL) == original['decoder'] and original['query'] == archives.QUERY
    manifest = dict(query=archives.QUERY, arm=arm, batch=seed, initial=START, training_decision=sha(decision_file),
                    policies={arm: dict(adapter=choice['sha256'], proof=sha(decision_file))},
                    panels=PANELS, roster=sha(run / 'roster.json'), wrapper=sha(Path(__file__)),
                    decoder=original['decoder'], score_inputs=original['score_inputs'])
    record(run / 'inputs/manifest.json', manifest)
    env = dict(historic, manifest=sha(run / 'inputs/manifest.json'), feedback=sha(run / 'feedback_verified.json'),
               arrows={split: historic['arrows'][split]})
    record(run / 'inputs/server_lock.json', env)
    decoder = module('greedy_prediction', archives.CANONICAL)
    for fn in (decoder.policy, decoder.greedy, decoder.reader, decoder.setup):
        assert sha(Path(inspect.getfile(fn))) == env['functions'][fn.__name__]
    assert sha(BASE / 'source_transfer_2h_20261125/scratch/export/cup_native_trace.pt') == env['reader']
    assert sha(decoder.ASSETS / 'ucm' / f'ucm_caption_karpathy_label_{split}.arrow') == env['arrows'][split]
    decoder.ROOT = run
    decoder.weights = lambda tag: adapter.parent
    decoder.locked = lambda: (manifest, rows)
    marker = 'for panel in ("official","extra"):'
    body = textwrap.dedent(inspect.getsource(decoder.generate))
    assert body.count(marker) == 1
    exec(compile(body.replace(marker, 'for panel in ' + repr(tuple(PANELS)) + ':'), str(archives.CANONICAL), 'exec'),
         decoder.__dict__)
    if not (run / 'complete.json').exists():
        decoder.generate(arm)
    archives.ROOT, archives.PANELS = run, PANELS
    output = {}
    for panel in PANELS:
        selected = [r for r in rows if r['panel'] == panel]
        output[panel] = archives.verify_and_archive(run, arm, panel, selected, choice['sha256'],
                                                     sha(run / 'inputs/server_lock.json'))
    record(run / 'complete.json', output)


if __name__ == '__main__':
    main(sys.argv[1],sys.argv[2])
