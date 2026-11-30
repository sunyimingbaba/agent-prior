"""Ensure that the three on-policy comparisons differ only in sampling seeds and output paths."""
import hashlib
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
FIRST=HERE.parent
REPEATS={"a":231000000,"b":231100000,"c":231200000}


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def read(p):
    return json.loads(p.read_bytes())


def main():
    first=read(FIRST/"training_lock.json")
    names=[r["image"] for r in read(FIRST/"inputs/roster.json")["rows"]]
    assert len(names)==40 and len(set(names))==40
    results={}
    seed_sets={}
    for label,base in REPEATS.items():
        h=FIRST if label=="a" else HERE/label
        lock=read(h/"training_lock.json")
        assert first.keys()==lock.keys()
        for k in first:
            if k not in {"code","seed_base"}:
                assert lock[k]==first[k],(k,label)
        assert lock["seed_base"]==base
        for f,digest in lock["code"].items():
            source=h/"training"/f
            assert sha(source)==digest
            assert source.read_bytes().replace(str(base).encode(),b"231000000")==(FIRST/"training"/f).read_bytes()
        assert sha(h/"inputs/manifest.json")==lock["inputs"]
        manifest=read(h/"inputs/manifest.json")
        assert all(sha(h/"inputs"/f)==v for f,v in manifest["files"].items())
        arms={}
        for arm in ("strict","new"):
            folder=h/"models"/arm
            c=read(folder/"complete.json")
            assert c["lock"]==sha(h/"training_lock.json") and c["initial"]==lock["adapter"]
            assert c["steps"]==len(names) and c["train"]==manifest["files"]["roster.json"] and c["scores"]==sha(folder/"steps.json")
            z=read(folder/"steps.json")
            assert [r["image"] for r in z]==names
            assert [r["rng"] for r in z]==[base+i*1000 for i in range(40)]
            assert all(len(r["scores"])==len(r["advantage"])==8 for r in z)
            audit=read(h/"audit/result.json")["arms"][arm]
            assert audit["final"]==c["final"] and audit["steps_sha256"]==c["scores"]
            arms[arm]=dict(initial=c["initial"],adapter=c["final"],score=c["scores"],updates=c["updates"])
        seed_sets[label]=set(base+i*1000 for i in range(40))
        results[label]=dict(seed_base=base,locked_training_files=len(lock["code"]),rows=40,arms=arms)
    assert all(seed_sets[u].isdisjoint(seed_sets[v]) for u in seed_sets for v in seed_sets if u!=v)
    (HERE/"training_parity.json").write_text(json.dumps(results,indent=2)+"\n")


if __name__=="__main__":
    main()
