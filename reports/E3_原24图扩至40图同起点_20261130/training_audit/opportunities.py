"""Replay the strict reward filters on archived online samples from both 40-image runs."""
from fractions import Fraction
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
PREVIOUS=ROOT.parent/"E3_原24图单步细节保护_20261130/扩充可行性/拟议清单.json"


def read(path):
    return json.loads(path.read_bytes())


def diagnose(steps, proposed):
    rows=[]
    for s in steps:
        rr=s["scores"]
        ab=[row["ab"] for row in rr]
        hits=[sum(x>0 for x in pair) for pair in ab]
        weak=[min(pair) for pair in ab]
        other=[row["rr"] for row in rr]
        base=s["retrieval"]
        top=[i for i,v in enumerate(base) if v==max(base)]
        assert s["r2_slot"]==top[0]
        reward_candidate=[i for i,v in enumerate(base) if v<max(base)]
        detail_candidate=[i for i in reward_candidate if hits[i]*len(top)>sum(hits[j] for j in top)]
        margin_candidate=[i for i in detail_candidate if weak[i]>max(weak[j] for j in top)]
        qualified=[i for i in margin_candidate if all(
            Fraction(other[i][k])*len(top)>=sum(Fraction(other[j][k]) for j in top)
            for k in range(len(other[i])))]
        assert bool(qualified)==(s["retrieval"]!=s["strict"])
        winner=s["strict_slot"]
        stranded=bool(qualified) and winner not in qualified and winner not in top
        tie_case=None
        if stranded:
            tie_case=dict(qualified=qualified, r2_slot=s["r2_slot"], strict_slot=winner,
                          ab_correct=hits, raw=s["retrieval"], redistributed=s["strict"])
        rows.append(dict(image=s["image"], qualified_bypassed=stranded, bypass_example=tie_case, original=proposed[s["image"]]["original"],
                         frozen_detail_gain=proposed[s["image"]]["strict_detail"],
                         more_hits_any=any(v>hits[top[0]] for v in hits),
                         more_hits_below_top=bool(detail_candidate),plus_weaker_margin=bool(margin_candidate),
                         plus_all_visible_captions=bool(qualified),
                         strict_selected_more=hits[s["strict_slot"]]>hits[top[0]]))
    out={}
    for cohort,select in {"all":rows,"original":[r for r in rows if r["original"]],
                         "added":[r for r in rows if not r["original"]],
                         "frozen10":[r for r in rows if r["frozen_detail_gain"]]}.items():
        out[cohort]=dict(images=len(select))
        out[cohort].update({key:sum(r[key] for r in select) for key in
                           ("more_hits_any","more_hits_below_top","plus_weaker_margin","plus_all_visible_captions","strict_selected_more","qualified_bypassed")})
    return dict(groups=rows,counts=out)


def main():
    assert hashlib.sha256(PREVIOUS.read_bytes()).hexdigest()==read(ROOT/"inputs/manifest.json")["approved_selection"]
    proposed={r["image"]:r for r in read(PREVIOUS)["rosters"]["proposed"]["selected_images"]}
    results={arm:diagnose(read(ROOT/"models"/arm/"steps.json"),proposed) for arm in ("strict","new")}
    target=ROOT/"training_audit"/"opportunities.json"
    target.write_text(json.dumps(results,ensure_ascii=False,indent=2)+"\n")


if __name__=="__main__":
    main()
