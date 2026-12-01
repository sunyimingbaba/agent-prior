from pathlib import Path
from common import ROOT, BASE, RAW, VIS, ASSETS, GAL, ORIGINAL, digest, read, save

cfg=read(RAW/'lock.json')
roster=read(GAL/'roster.json')['rows']
sources=[RAW/'lock.json',GAL/'roster.json',GAL/'rows.json',GAL/'gallery.npz',
         BASE/'relation_candidates_20261120/native/features.pt',
         BASE/'source_transfer_2h_20261125/code/full_traces.py',
         BASE/'image_only_pair_reward_20261128/first_round/training/batch.py',
         ORIGINAL/'code/policy.py',ORIGINAL/'code/readouts.py',ORIGINAL/'code/shared.py',
         ORIGINAL/'R0/adapter/adapter_model.safetensors',
         ASSETS/'models/Qwen2.5-VL-7B-Instruct/generation_config.json',
         BASE/'strict_full40_20261201/feasibility/opportunity_216.json']
for panel in ('98','118'):
    sources.extend([RAW/'records'/panel/'complete.json',VIS/(panel+'.npz')])
manifests={p:read(RAW/'records'/p/'complete.json')['files'] for p in ('98','118')}
records = {}
for row in roster:
    name = row['image']
    panel, = [p for p,files in manifests.items() if name in files]
    src = RAW/'records'/panel/(name+'.pt')
    assert digest(src)==manifests[panel][name]
    records[name]=dict(panel=panel,sha256=manifests[panel][name])
assert len(records)==len(roster)==40 and len({r['pair'] for r in roster})==20
assert digest(ORIGINAL/'R0/adapter/adapter_model.safetensors')==cfg['adapter']=='31d99b00278ea09070c564a3a6f6799d2bc72259378ff692b3e946318455990a'
assert digest(VIS/'98.npz')=='fc564256a9dcd9e2aa38ad2cb6cd3695d9eb1ab88dcaf591d91a4c03ba39e7a8'
assert digest(VIS/'118.npz')=='55f8d3543f832d7c64262b43ab1be89bc0e5d83ecf59fc398cee8b5f1f8a30c4'
local=[*sorted((ROOT/'code').glob('*.py')),*sorted((ROOT/'code').glob('*.sh')),ROOT/'实验口径.md']
lock=dict(local={str(f.relative_to(ROOT)):digest(f) for f in local},external={str(f):digest(f) for f in sources},
          images=[r['image'] for r in roster],records=records,initial=cfg['adapter'],template=cfg['template'],question=cfg['query'],
          seeds='412010000 + 1000*roster_index + 10*slot + continuation_turn',
          actual_first_call={'clean':143,'mixed':4},first_no_tool=173,scope='40 train images only')
if (ROOT/'lock.json').exists():assert read(ROOT/'lock.json')==lock
else:save(ROOT/'lock.json',lock)
print(digest(ROOT/'lock.json'))
