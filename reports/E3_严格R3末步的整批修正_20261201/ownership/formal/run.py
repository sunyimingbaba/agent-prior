"""Apply a heldout-approved ownership update to the locked 210 test images exactly once."""
from collections import Counter
from importlib.util import module_from_spec, spec_from_file_location
import inspect
from pathlib import Path
import sys
import textwrap

STAGE = Path(__file__).resolve().parents[1]
BASE = STAGE.parent
COMMON = BASE / 'strict_full40_20261201/decode/run.py'


def main(arm):
    assert STAGE.name == 'strict_full40_owner_20261201' and arm in ('rank','joint')
    spec=spec_from_file_location('holdout_decoder',COMMON)
    fixed=module_from_spec(spec)
    spec.loader.exec_module(fixed)
    verify=fixed.module('registered_archiver',fixed.ARCHIVER)
    read,sha,store=verify.read,verify.sha,verify.record
    assert sha(fixed.ARCHIVER)=='5102a99d95a3a15fd91665ad2dd37a566ddad5bb60140c8ab4b0015a701554d6'
    gatefile=STAGE/'evaluation/decision.json'
    gate=read(gatefile)
    assert gate['pass_to_formal'] and arm in gate['formal_new_decodes']
    decfile=STAGE/'training_decision.json'
    dec=read(decfile)
    choice=dec['arms'][arm]
    assert choice['accepted'] and dec['initial_sha256']==fixed.START
    adapter=Path(choice['adapter'])
    assert adapter==STAGE/'batches/a/models'/arm/'adapter' and sha(adapter/'adapter_model.safetensors')==choice['sha256']
    historic=read(fixed.REFERENCE/'inputs/server_lock.json',fixed.HISTORIC)
    original=read(fixed.REFERENCE/'inputs/manifest.json',historic['manifest'])
    rows=[r for r in read(fixed.REFERENCE/'roster.json',original['roster']) if r['panel']=='official']
    assert len(rows)==len({r['image'] for r in rows})==len({r['rgb'] for r in rows})==210
    assert {r['split'] for r in rows}=={'test'}
    assert rows==read(verify.FORM/'inputs/roster.json','2876e565789c40817cc3ff4dbab09a5be6057d64af2b1c63d76a6dd81b69d132')
    gallery=read(BASE/'greedy_joint_rank40/inputs/rows.json','e59254baf89c0693850dd80458e64d3a703a126151332fcd74845da5dd70d866')
    assert {r['rgb'] for r in rows}.isdisjoint(r['rgb_sha256'] for r in gallery)
    feedback=read(fixed.REFERENCE/'feedback_verified.json',historic['feedback'])
    feedback['checks']={r['rgb']:feedback['checks'][r['rgb']] for r in rows}
    assert all(r['feedback']==feedback['checks'][r['rgb']]['feedback'] for r in rows)
    run=STAGE/'formal/runs'/arm
    store(run/'roster.json',rows)
    store(run/'feedback_verified.json',feedback)
    manifest=dict(query=verify.QUERY,arm=arm,batch='a',initial=fixed.START,training_decision=sha(decfile),
                  heldout_decision=sha(gatefile),policies={arm:dict(adapter=choice['sha256'],proof=sha(decfile))},
                  panels={'official':210},roster=sha(run/'roster.json'),wrapper=sha(Path(__file__)),
                  decoder=original['decoder'],score_inputs=original['score_inputs'])
    assert manifest['decoder']==sha(verify.CANONICAL)
    store(run/'inputs/manifest.json',manifest)
    env=dict(historic,manifest=sha(run/'inputs/manifest.json'),feedback=sha(run/'feedback_verified.json'),
             arrows={'test':historic['arrows']['test']})
    store(run/'inputs/server_lock.json',env)
    decoder=fixed.module('formal_native',verify.CANONICAL)
    for fn in (decoder.policy,decoder.greedy,decoder.reader,decoder.setup):
        assert sha(Path(inspect.getfile(fn)))==env['functions'][fn.__name__]
    assert sha(BASE/'source_transfer_2h_20261125/scratch/export/cup_native_trace.pt')==env['reader']
    assert sha(decoder.ASSETS/'ucm/ucm_caption_karpathy_label_test.arrow')==env['arrows']['test']
    decoder.ROOT=run
    decoder.weights=lambda _:adapter.parent
    decoder.locked=lambda:(manifest,rows)
    marker='for panel in ("official","extra"):'
    body=textwrap.dedent(inspect.getsource(decoder.generate))
    assert body.count(marker)==1
    exec(compile(body.replace(marker,'for panel in ("official",):'),str(verify.CANONICAL),'exec'),decoder.__dict__)
    if not (run/'complete.json').exists():
        decoder.generate(arm)
    verify.ROOT,verify.PANELS=run,{'official':210}
    archive=verify.verify_and_archive(run,arm,'official',rows,choice['sha256'],sha(run/'inputs/server_lock.json'))
    store(run/'complete.json',{'official':archive})


if __name__=='__main__':
    main(sys.argv[1])
