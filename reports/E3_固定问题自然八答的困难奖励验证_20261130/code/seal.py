"""Recheck each source image, pair, wording and protected caption from the UCM train table."""
from collections import defaultdict
from pathlib import Path
import hashlib
import io
from PIL import Image
import pyarrow as pa
import pyarrow.ipc as ipc
import torch
from layout import ROOT, QUERY, read, save, sha

REPORTS = ROOT.parent
SOURCES = {'98':'E3_双收益回答对的偏好训练_20261127/validation98/fresh98','118':'E3_困难奖励跨图跨措辞校准_20261127/followup_pool'}
PRIOR = REPORTS / 'E3_仅据图像的单次检索与双向困难奖励_20261128'


def main():
    train = read(PRIOR/'first_round/inputs/roster.json')['rows']
    eval_rows = read(PRIOR/'image_only/inputs/roster.json')
    known={r['rgb_sha256'] for r in train}|{r['rgb'] for r in eval_rows}
    assert len(known)==24+210+164
    table=ipc.open_file(pa.memory_map(str(Path.home()/'cup-deploy-assets/arrow/ucm/ucm_caption_karpathy_label_train.arrow'))).read_all()
    proofs={}
    for tag, path in SOURCES.items():
        folder=REPORTS/path
        rows=read(folder/'inputs/rows.json')
        lock=read(folder/'inputs/manifest.json')
        assert all(sha(folder/'inputs'/f)==h for f,h in lock['compiled'].items())
        V=torch.load(folder/'inputs/vectors.pt',map_location='cpu',weights_only=True)
        feedback=read(folder/'feedback_verified.json')['images']
        groups=defaultdict(list)
        for r in rows:
            row=r['row']
            assert table['caption'][row].as_py()==r['captions'] and table['path'][row].as_py()==r['image']
            im=Image.open(io.BytesIO(table['image'][row].as_py())).convert('RGB')
            assert hashlib.sha256(im.tobytes()).hexdigest()==r['rgb_sha256'] and r['rgb_sha256'] not in known
            assert len(r['alt_ids'])>=2 and V[r['image']].shape==(12,768)
            assert (r['rgb_sha256'],r['feedback'])==(feedback[r['image']]['rgb'],feedback[r['image']]['feedback'])
            known.add(r['rgb_sha256'])
            groups[r['pair']].append(r)
        for group in groups.values():
            a,b=sorted(group,key=lambda r:r['side'])
            assert a['side']==0 and b['side']==1 and a['attribute']==b['attribute']
            assert all(a[k]==b[k][::-1] for k in 'ABDE')
            u,v=V[a['image']],V[b['image']]
            assert torch.equal(u[::2],v[1::2]) and torch.equal(u[1::2],v[::2])
        assert len(rows)==2*len(groups)==int(tag)
        proofs[tag]={f:sha(folder/f) for f in ('inputs/rows.json','inputs/vectors.pt','inputs/manifest.json','feedback_verified.json')}
    previous=read(PRIOR/'first_round/inputs/train_lock.json')
    protocol=read(PRIOR/'image_only/records/a_r2/official/complete.json')
    assert previous['query']==protocol['query']==QUERY
    files=sorted((ROOT/'code').glob('*.py')) + [ROOT/'code/run.sh',ROOT/'事前口径.md']
    data=dict(query=QUERY,template=protocol['template'],sources=proofs,files={str(p.relative_to(ROOT)):sha(p) for p in files},
              input_exclusions={str(p.relative_to(REPORTS)):sha(p) for p in (PRIOR/'image_only/inputs/roster.json',PRIOR/'first_round/inputs/roster.json')},
              adapter=previous['starts']['a'],sampler=previous['sampler'],redistribution=previous['redistribution'],
              batch=previous['files']['training/batch.py'],common=previous['files']['training/common.py'],
              reader=sha(REPORTS/'E3_回填后双收益训练图筛选_20261127/scoring/code/pool_reader.py'))
    if (ROOT/'lock.json').exists():
        assert read(ROOT/'lock.json')==data
    else:
        save(ROOT/'lock.json',data)

if __name__=='__main__':
    main()
