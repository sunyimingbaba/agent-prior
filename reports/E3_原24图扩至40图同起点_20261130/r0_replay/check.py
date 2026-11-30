"""Re-score the saved R0 A terminal vectors with the independent training-audit CPU reader."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT/"audit"))
import verify_training as audit


def main():
    complete=audit.read(HERE/"complete.json")
    assert audit.sha(HERE/"steps.json")==complete["steps"]
    assert audit.sha(HERE/"replay.py")==complete["script"]
    steps=audit.read(HERE/"steps.json")
    rows=audit.read(ROOT/"inputs/roster.json")["rows"]
    assert [s["image"] for s in steps]==[r["image"] for r in rows] and len(rows)==40
    audit.pool_reader.SCORING=audit.PANELS["98"]
    reader=audit.pool_reader.Reader()
    assert torch.get_num_threads()==4
    hard={}
    for t,p in audit.PANELS.items():
        vec=torch.load(p/"inputs/vectors.pt",map_location="cpu",weights_only=True)
        hard.update({r["image"]:vec[r["image"]][:4].double() for r in rows if r["panel"]==t})
    with np.load(ROOT/"inputs/gallery.npz") as bank:
        gold=bank["gold"];visible=bank["visible_ids"];hidden=bank["hidden_mask"]
        galleries={a:bank["sim"].copy() for a in ("strict","new")}
        np.testing.assert_array_equal(bank["even_mask"],reader.even)
    for step,row in zip(steps,rows):
        name=row["image"]; p=HERE/"records"/(name+".pt"); s=HERE/"records"/(name+".npy")
        assert audit.sha(p)==step["trace"] and audit.sha(s)==step["sims"]
        raw=torch.load(p,map_location="cpu",weights_only=True)
        assert raw["rng"]==step["rng"] and raw["image"]==name and raw["adapter"]==complete["adapter"]
        items,sims=audit.project(reader,row,raw["terminal_hidden"],hard[name],visible,hidden)
        assert items==step["scores"]
        np.testing.assert_array_equal(sims,np.load(s))
        r2,strict,ab=audit.rewards(items)
        top=int(strict.argmax());base=int(r2.argmax())
        allowed=[top] if top!=base else [j for j in range(8) if (ab[j]>=ab[top]).all()]
        index=row["gallery_index"]
        for arm,gal in galleries.items():
            observed=step["arms"][arm];np.testing.assert_array_equal(observed["strict"],strict)
            np.testing.assert_array_equal(observed["retrieval"],r2)
            assert observed["strict_slot"]==top and observed["r2_slot"]==base and observed["allowed"]==allowed
            gal[index]=sims[top];before=audit.averages(gal,gold);new=top;best=before[0]
            for k in allowed:
                gal[index]=sims[k];v=audit.averages(gal,gold)
                if v[0]>best+1e-12 and (v[1:]>=before[1:]-1e-12).all():
                    best=v[0];new=k
            win=new if arm=="new" else top
            assert observed["winner"]==win and observed["joint_proposal"]==new
            gal[index]=sims[win];np.testing.assert_allclose(audit.averages(gal,gold),observed["visible_after"],atol=1e-13,rtol=0)
            reward=strict.copy();reward[[top,win]]=reward[[win,top]]
            np.testing.assert_array_equal(reward,observed["reward"])
    (HERE/"audit.json").write_text(json.dumps(dict(rows=len(steps),candidates=8*len(steps),score_sha=audit.sha(HERE/"steps.json"),
        checker_sha=audit.sha(Path(__file__)),source_audit_sha=audit.sha(ROOT/"audit/verify_training.py")),indent=2)+"\n")

if __name__=="__main__":
    main()
