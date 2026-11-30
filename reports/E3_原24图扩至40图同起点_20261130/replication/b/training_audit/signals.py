"""Count effective changes in the observed eight online samples for each training group."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads(path.read_bytes())


def main():
    short = read(ROOT / "inputs" / "roster.json")["rows"]
    proposals = read(ROOT / "inputs" / "eligibility.json")
    original = set(proposals["original"])
    assert len(original) == 24 and len(proposals["added"]) == 16
    assert original.isdisjoint(proposals["added"])
    assert original.union(proposals["added"]) == {r["image"] for r in short}
    detail = {}
    for arm in ("strict", "new"):
        log = read(ROOT/"models"/arm/"steps.json")
        completion = read(ROOT/"models"/arm/"complete.json")
        assert len(log) == 40 and completion["steps"] == len(log)
        assert [r["image"] for r in log] == [r["image"] for r in short]
        assert hashlib.sha256((ROOT/"models"/arm/"steps.json").read_bytes()).hexdigest()==completion["scores"]
        rows = []
        for step, train in zip(log,short):
            base, strict, winner = step["r2_slot"], step["strict_slot"], step["winner"]
            answers = step["scores"]
            correct = [sum(z>0 for z in a["ab"]) for a in answers]
            switched = step["reward"] != step["strict"]
            improvement = correct[strict] > correct[base]
            if switched:
                assert winner != strict and base == strict
                assert all(a>=b for a,b in zip(answers[winner]["ab"],answers[strict]["ab"]))
                assert step["visible_after"][0] > step["visible_before"][0] + 1e-12
                assert all(a>=b-1e-12 for a,b in zip(step["visible_after"][1:],step["visible_before"][1:]))
            rows.append(dict(step=step["step"], image=step["image"], attribute=train["attribute"],
                             cohort="original" if step["image"] in original else "added",
                             detail_improved=improvement, strict_minus_r2_correct=correct[strict]-correct[base],
                             extra_retrieval_update=switched,
                             visible_mR_gain=step["visible_after"][0]-step["visible_before"][0]))
        summary = {}
        for cohort in ("original", "added", "all"):
            ss = [r for r in rows if cohort == "all" or r["cohort"] == cohort]
            summary[cohort]=dict(images=len(ss),
                                 strict_detail_groups=sum(r["detail_improved"] for r in ss),
                                 extra_retrieval_groups=sum(r["extra_retrieval_update"] for r in ss))
        detail[arm]=dict(summary=summary,final=completion["final"],updates=completion["updates"],rows=rows)
    target=ROOT/"training_audit"/"signals.json"
    target.write_text(json.dumps(detail,ensure_ascii=False,allow_nan=False,indent=2)+"\n")


if __name__=="__main__":
    main()
