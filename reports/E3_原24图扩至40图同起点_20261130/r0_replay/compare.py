"""Compare visible training decisions, holding gallery initialization and image order fixed."""
import hashlib
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
FROZEN=ROOT.parent/"E3_原24图单步细节保护_20261130/扩充可行性/拟议清单.json"


def read(p):
    return json.loads(p.read_bytes())


def summarize(rows):
    out={}
    for name in ("original","added","all"):
        sub=[r for r in rows if name=="all" or name==r["cohort"]]
        out[name]=dict(images=len(sub),strict_extra_correct_groups=sum(r["detail"] for r in sub),
                       eligible_nontied_joint=sum(r["joint"] for r in sub))
    return out


def metrics(options,scores):
    correct=[sum(m>0 for m in q["ab"]) for q in scores]
    s,b,j=options["strict_slot"],options["r2_slot"],options["joint_proposal"]
    return dict(detail=correct[s]>correct[b],joint=options["strict"][s]!=options["strict"][j])


def main():
    proposal=read(FROZEN)["rosters"]["proposed"]["selected_images"]
    assert read(ROOT/"inputs/manifest.json")["approved_selection"]==hashlib.sha256(FROZEN.read_bytes()).hexdigest()
    fixed=read(HERE/"steps.json"); audit=read(HERE/"audit.json")
    assert hashlib.sha256((HERE/"steps.json").read_bytes()).hexdigest()==audit["score_sha"]
    online={arm:read(ROOT/"models"/arm/"steps.json") for arm in ("strict","new")}
    arms={x:[] for x in ("frozen","fixed_strict_gallery","fixed_joint_gallery","online_strict","online_new")}
    for k,(p,row) in enumerate(zip(proposal,fixed)):
        common=dict(image=row["image"],cohort="original" if p["original"] else "added")
        assert p["image"]==row["image"] and row["rng"]==231000000+1000*k
        arms["frozen"].append(dict(**common,detail=p["strict_detail"],joint=p["new_effective"]))
        for arm,d in online.items():
            assert d[k]["rng"]==row["rng"] and d[k]["image"]==row["image"]
            arms["online_"+arm].append(dict(**common,**metrics(d[k],d[k]["scores"])))
            label="strict" if arm=="strict" else "joint"
            arms["fixed_"+label+"_gallery"].append(dict(**common,**metrics(row["arms"][arm],row["scores"])))
    summary={a:summarize(z) for a,z in arms.items()}
    extras={}
    for a,z in arms.items():
        extras[a]={}
        for key in ("joint","detail"):
            curr={r["image"] for r in z if r[key]};ref={r["image"] for r in arms["frozen"] if r[key]}
            extras[a][key]=dict(overlap=sorted(curr&ref),new=sorted(curr-ref),lost=sorted(ref-curr))
    (HERE/"comparison.json").write_text(json.dumps(dict(counts=summary,compared_to_frozen=extras,rows=arms,
               reused_images=[z["image"] for z in fixed if z["origin"]!="fresh"]),indent=2,ensure_ascii=False)+"\n")

if __name__=="__main__":
    main()
