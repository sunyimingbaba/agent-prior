"""Take every intact pair remaining in the 270-image training-side pool after the recorded exclusions."""
from collections import Counter, defaultdict
from importlib.util import spec_from_file_location, module_from_spec
from pathlib import Path
import hashlib
import io
import json

import pyarrow as pa
import pyarrow.ipc as ipc
import torch
from PIL import Image

ROOT=Path(__file__).resolve().parent
REPORTS=ROOT.parents[1]
PRIOR=REPORTS/"E3_先验选答的双向召回对照_20261130"
LAST=REPORTS/"E3_双收益24图同起点单次生成_20261130"
MIXED=REPORTS/"E3_训练侧细节覆盖与双收益核查_20261130"
spec=spec_from_file_location("original_panel",PRIOR/"independent/manifest.py")
orig=module_from_spec(spec);spec.loader.exec_module(orig)


def main():
    sources={}
    banned={}
    def load(p):
        sources[str(p.relative_to(REPORTS))]=orig.sha(p)
        return orig.read(p)
    for name,(p,size) in orig.PANELS.items():
        x=load(p);rows=x["rows"] if isinstance(x,dict) else x
        assert len(rows)==size
        banned[name]={r["rgb_sha256"] for r in rows}
    for name,p in (("panel110",PRIOR/"independent/cohort.json"),("panel66",PRIOR/"independent_remaining/cohort.json"),
                   ("screened24",LAST/"inputs/roster.json"),("entire_reward_gallery216",LAST/"inputs/rows.json"),
                   ("balanced24",MIXED/"balanced/roster.json")):
        x=load(p);rows=x["rows"] if isinstance(x,dict) else x
        banned[name]={r["rgb_sha256"] for r in rows}
    pool=orig.POOL/"scoring/inputs"
    rows=load(pool/"rows.json")
    vectors_file=pool/"vectors.pt"
    proof=load(pool/"manifest.json")
    assert orig.sha(vectors_file)==proof["compiled"]["vectors.pt"]
    assert orig.sha(pool/"rows.json")==proof["compiled"]["rows.json"]
    sources[str(vectors_file.relative_to(REPORTS))]=orig.sha(vectors_file)
    vectors=torch.load(vectors_file,map_location="cpu",weights_only=True)
    labels=load(orig.CAL/"collection/inputs/catalog.json")["pool270"]
    feedback=load(orig.POOL/"sampling/feedback_verified.json")["images"]
    pairs=defaultdict(list)
    for r in rows:pairs[r["pair"]].append(r)
    assert len(pairs)==135
    excluded=set.union(*banned.values())
    selected=[]
    with pa.memory_map(str(orig.TABLE)) as raw:
        table=ipc.open_file(raw).read_all()
        for k,rs in sorted(pairs.items(),key=lambda it:tuple(sorted(r["rgb_sha256"] for r in it[1]))):
            left,right=sorted(rs,key=lambda r:r["side"])
            if excluded.intersection(r["rgb_sha256"] for r in rs):continue
            assert (left["side"],right["side"])==(0,1) and left["attribute"]==right["attribute"]
            for r in (left,right):
                n=r["image"];idx=r["row"];meta=labels[n];q=r["rgb_sha256"]
                assert (meta["rgb"], meta["attribute"],meta["side"],meta["pair"])==(q,r["attribute"],r["side"],k)
                assert r["split"]=="train" and table["path"][idx].as_py()==n
                assert table["caption"][idx].as_py()==r["captions"] and len(r["native_ids"])==5
                im=Image.open(io.BytesIO(table["image"][idx].as_py())).convert("RGB")
                assert hashlib.sha256(im.tobytes()).hexdigest()==q
                assert (feedback[n]["rgb"],feedback[n]["feedback"])==(q,r["feedback"])
                assert all(r[z]==meta["texts"][z] for z in "ABDE")
                selected.append(dict(r,F=meta["texts"]["F"],G=meta["texts"]["G"]))
            for z in "ABDEFG":assert labels[left["image"]]["texts"][z]==labels[right["image"]]["texts"][z][::-1]
            a,b=vectors[left["image"]],vectors[right["image"]]
            assert a.shape==(12,768) and torch.equal(a[::2],b[1::2]) and torch.equal(a[1::2],b[::2])
    assert len(selected)==len({r["rgb_sha256"] for r in selected})==24
    assert len(set(r["pair"] for r in selected))==12
    attrs=dict(sorted(Counter(r["attribute"] for r in selected).items()))
    assert attrs=={"bridge_slope":2,"field_curve":2,"house_pool":10,"parking_axis":6,"roof_hue":4}
    result=dict(source_pool_images=len(rows),source_pool_pairs=len(pairs),images=len(selected),pairs=12,
                rule="All whole natural pairs remaining after all listed RGB exclusions, ordered by their sorted RGB hashes and then side.",
                query="Describe the visible features of this remote sensing image.",
                training_arrow_sha256=orig.sha(orig.TABLE),attribute_images=attrs,files=sources,
                excluded_images={k:len(v) for k,v in banned.items()},
                rgb_intersections={k:len(v.intersection(r["rgb_sha256"] for r in selected)) for k,v in banned.items()},
                historical_use="UCM train images with labels previously made in caption-conditioned research. Distinct from current reward, policy training, and 176 validation images.",
                rows=selected)
    out=ROOT/"cohort.json"
    payload=(json.dumps(result,ensure_ascii=False,indent=2)+"\n").encode()
    if out.exists():assert out.read_bytes()==payload
    else:out.write_bytes(payload)
    print(orig.sha(out))

if __name__=="__main__":main()
