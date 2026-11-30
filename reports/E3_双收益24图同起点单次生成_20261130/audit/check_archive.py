"""Check the new scoring service on one archived R0-A trajectory in each source panel."""
import base64
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch
from verify_training import BASE, HOME, PANELS, read, rewards, sha

@torch.inference_mode()
def main():
    roster=read(HOME/"inputs/roster.json")["rows"]
    old=BASE/"image_only_candidates_20261130"
    raw_bank=torch.load(BASE/"relation_candidates_20261120/native/features.pt",weights_only=True,map_location="cpu")
    torch.set_num_threads(4)
    bank=raw_bank["features"].double()
    with np.load(HOME/"inputs/gallery.npz") as g:
        hidden=g["hidden_mask"];even=g["even_mask"];visible=g["visible_ids"];gold=g["sim"]
    proc=subprocess.Popen([sys.executable,"-Bu",str(HOME/"training/reader.py")], stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE,text=True,env=dict(os.environ,CUDA_VISIBLE_DEVICES=""))
    result={}
    try:
        assert proc.stdout.readline().strip()=="READY"
        for tag, folder in PANELS.items():
            row=next(r for r in roster if r["panel"]==tag)
            name=row["image"]
            path=old/"records"/tag/(name+".pt")
            assert sha(path)==row["source_record_sha256"]
            raw=torch.load(path,weights_only=True,map_location="cpu")
            source=old/"scores"/tag/(name+".json")
            archived=read(source)
            data_path=BASE/"candidate_joint_mr_20261130/features/data"/(tag+".npz")
            with np.load(data_path) as data:
                j=list(data["images"]).index(name)
                vecs=data["visual"][j].astype(float)
            msg={"image":name,"hidden":base64.b64encode(raw["terminal_hidden"].float().contiguous().numpy().tobytes()).decode()}
            proc.stdin.write(json.dumps(msg)+"\n")
            proc.stdin.flush()
            new=json.loads(proc.stdout.readline()); items=new["items"]
            r2,strict,ab=rewards(items)
            tx=np.array(archived["text_scores"])
            np.testing.assert_array_equal(ab,tx[:,:4:2]-tx[:,1:4:2])
            np.testing.assert_array_equal(r2,archived["r2"])
            projection=np.stack(vecs)@bank.numpy().T
            np.testing.assert_array_equal(projection[:,visible],np.array(new["sim"]))
            np.testing.assert_allclose(projection[strict.argmax(),visible],gold[row["gallery_index"]],atol=1e-13,rtol=0)
            neg=even.copy();neg[row["native_ids"]]=False
            altneg=~even & ~hidden;altneg[row["native_ids"]]=False
            allneg=~even;allneg[row["native_ids"]]=False
            for k,v in enumerate(vecs):
                scores=bank@torch.from_numpy(v)
                margin=float(scores[row["native_ids"][0]]-scores[neg].max())
                assert margin==items[k]["margin"]
                for cols,mask,want in [(row["alt_ids"],allneg,archived["rr"][k]),
                                       (row["visible_alt_ids"],altneg,items[k]["rr"])]:
                    expected=[]
                    for c in cols:
                        hi=int((scores[mask]>scores[c]).sum())
                        tie=int((scores[mask]==scores[c]).sum())
                        expected.append(float(np.mean(1/np.arange(1+hi,2+hi+tie))))
                    np.testing.assert_array_equal(expected,want)
            result[tag]=dict(image=name,slots=8,strict_slot=int(strict.argmax()),raw_native_features=sha(data_path),
                             source_scores=sha(source),source_record=sha(path),visible_alt_ids=row["visible_alt_ids"],
                             recomputed_margin_AB_R2_old_and_protected_RR_visible_gallery="matched")
    finally:
        proc.stdin.close();proc.wait()
    path=HOME/"audit/archive_parity.json"
    path.write_text(json.dumps(dict(script=sha(Path(__file__)),reader=sha(HOME/"training/reader.py"),panels=result),indent=2)+"\n")
if __name__=="__main__":
    main()
