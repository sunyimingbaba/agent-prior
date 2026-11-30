"""Summarize in-slot equality of regenerated response tokens and continuous terminal vectors."""
import hashlib
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
STAGE=HERE.parent


def read(f):
    return json.loads(f.read_bytes())


def sha(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()


def main():
    seed=STAGE/"inputs/source_rng.json"
    source=read(seed)
    lock=read(STAGE/"training_lock.json")
    assert sha(seed)==lock["source_rng"] and lock["seed_source"]=="hashed_R0_candidate_record_rng"
    original=set(read(STAGE/"inputs/eligibility.json")["original"])
    signal=read(HERE/"signals.json")
    result={}
    for arm in ("strict","new"):
        folder=STAGE/"models"/arm
        logs=read(folder/"steps.json")
        assert read(folder/"complete.json")["scores"]==sha(folder/"steps.json")
        audit=read(STAGE/"audit/result.json")["arms"][arm]
        assert audit["steps_sha256"]==sha(folder/"steps.json")
        groups=[]
        for i,z in enumerate(logs):
            assert z["step"]==i+1 and z["rng"]==source[z["image"]]
            a=z["matches_original_tokens"];v=z["matches_original_terminal"]
            assert len(a)==len(v)==8
            if i==0:assert all(a) and all(v)
            groups.append(dict(step=i+1,image=z["image"],cohort="original" if z["image"] in original else "added",
                               exact_token_routes=sum(a), exact_hidden=sum(v),both=sum(x and y for x,y in zip(a,v))))
        counts={}
        for key in ("all","original","added","after_first"):
            rows=groups if key=="all" else groups[1:] if key=="after_first" else [r for r in groups if r["cohort"]==key]
            counts[key]=dict(groups=len(rows),candidates=8*len(rows),same_tokens=sum(r["exact_token_routes"] for r in rows),
                same_terminal=sum(r["exact_hidden"] for r in rows),same_both=sum(r["both"] for r in rows),
                all_eight_tokens=sum(r["exact_token_routes"]==8 for r in rows))
        result[arm]=dict(counts=counts,groups=groups,signals=signal[arm]["summary"])
    (HERE/"overlap.json").write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n")


if __name__=="__main__":
    main()
