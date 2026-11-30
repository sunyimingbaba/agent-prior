"""Calculate native retrieval scores on visible training captions and A/B judgments."""
import os
import sys
import base64
import json
import numpy as np
import torch
from bind import HOME, PANELS, POOL, read, sha

sys.path.insert(0,str(POOL))
import pool_reader


@torch.inference_mode()
def main():
    protocol = os.fdopen(os.dup(1),'w',buffering=1)
    os.dup2(2,1)
    pool_reader.SCORING = PANELS['98']
    reader = pool_reader.Reader()
    inputs = HOME/'inputs'
    roster = {r['image']:r for r in read(inputs/'roster.json')['rows']}
    with np.load(inputs/'gallery.npz') as g:
        hidden, visible = g['hidden_mask'],g['visible_ids']
        np.testing.assert_array_equal(reader.even,g['even_mask'])
    hard = {}
    for tag,folder in PANELS.items():
        manifest = read(folder/'inputs/manifest.json')
        assert all(sha(folder/'inputs'/f)==h for f,h in manifest['compiled'].items())
        records = read(folder/'inputs/rows.json')
        targets = torch.load(folder/'inputs/vectors.pt',weights_only=True,map_location='cpu')
        for r in records:
            name=r['image']
            if name in roster:
                assert all(roster[name][k]==v for k,v in r.items())
                hard[name]=targets[name][:4].double()
    assert set(hard)==set(roster)
    print('READY',file=protocol)
    for line in sys.stdin:
        msg=json.loads(line)
        name=msg['image']
        row=roster[name]
        states=torch.from_numpy(np.frombuffer(base64.b64decode(msg['hidden']),dtype='<f4').copy().reshape(8,3584))
        pixels=reader.native.preprocess(reader.rgb(reader.images,row))[None]
        assert reader.images['caption'][row['row']].as_py()==row['captions']
        native=np.array(row['native_ids'])
        neg_r2=reader.even.copy()
        neg_alt=~reader.even & ~hidden
        neg_r2[native]=False
        neg_alt[native]=False
        alt=[k for k in row['alt_ids'] if not hidden[k]]
        assert alt==row['visible_alt_ids']
        cache, items, vectors = {},[],[]
        for state in states:
            key=state.numpy().tobytes()
            if key not in cache:
                rank=int(reader.proxy.score(state.tolist(),row['row'])[0])
                v=reader.native.img_embeds(pixels,agent_hidden=state[None])['image_feats'][0].double()
                s=reader.features@v
                ab=hard[name]@v
                rr=[]
                negatives=s[neg_alt]
                for k in alt:
                    hi=int((negatives>s[k]).sum())
                    tied=int((negatives==s[k]).sum())
                    rr.append(float(np.mean(1/np.arange(hi+1,hi+tied+2))))
                item=dict(rank=rank,margin=float(s[native[0]]-s[neg_r2].max()),ab=(ab[::2]-ab[1::2]).tolist(),rr=rr)
                cache[key]=(item,v.numpy())
            item,vec=cache[key]
            items.append(item)
            vectors.append(vec)
        sims=np.stack(vectors)@reader.features.numpy().T
        print(json.dumps(dict(items=items,sim=sims[:,visible].tolist()),allow_nan=False),file=protocol)


if __name__=='__main__':
    main()
