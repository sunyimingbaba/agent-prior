from pathlib import Path
import sys,json,gzip
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT.parent
ACT=BASE/"strict_full40_action_20261201"
OWNER=BASE/"strict_full40_owner_20261201"
sys.path.insert(0,str(OWNER/"training_audit"))
import verify as audit
import full

def main():
    r=full.prior.read
    stamp=r(ROOT/"records/complete.json")
    assert stamp["full"]==full.sha(ROOT/"records/closed.pt") and stamp["continuations"]==full.sha(ROOT/"records/continuations.json")
    roster=r(full.SOURCE/"inputs/roster.json")["rows"];info=r(full.SOURCE/"inputs/rows.json");pairs=r(full.SOURCE/"inputs/pairs.json")
    targets={key:torch.load(folder/"inputs/vectors.pt",weights_only=True,map_location="cpu") for key,folder in full.prior.PANELS.items()}
    v=torch.stack([targets[x["panel"]][x["image"]][:4] for x in roster]).double().reshape(40,2,2,-1).numpy()
    ab=v[:,:,0]-v[:,:,1]
    native=torch.load(audit.BANK,map_location="cpu",weights_only=True)["features"]
    with np.load(full.SOURCE/"inputs/gallery.npz") as g:
        frozen,pos=g["sim"].copy(),g["gold"].copy();t=g["visible_ids"].copy()
        vis=native[t].double().numpy()
    occ=r(OWNER/"inputs/visible_occurrences.json");ow,col=np.array(occ["owners"]),np.array(occ["columns"])
    paths=dict(direct=BASE/"strict_full40_20261201/evidence/start/greedy.pt",inline=ACT/"records/tool.pt",chat_closed=ROOT/"records/closed.pt")
    dest=ROOT/"evaluation";dest.mkdir(exist_ok=True)
    aggregate={};answers={}
    for tag,fp in paths.items():
        o=torch.load(fp,weights_only=True,map_location="cpu")
        z,rr=audit.metrics(o,roster,pairs,vis,frozen,pos,ab,ow,col,info,t)
        aggregate[tag]={k:float(v) if k in ("mR","rank_loss","detail_loss") else int(v) for k,v in z.items()}
        answers[tag]=np.array([q["AB_correct"] for q in rr if q["uses_generated_prior"]])
        (dest/(tag+".jsonl.gz")).write_bytes(gzip.compress(("\n".join(json.dumps(q) for q in rr)+"\n").encode(),mtime=0))
    ref=r(ACT/"evaluation/summary.json")["fixed_actions"]
    for ours,key in [("direct","direct"),("inline","tool")]:
        assert all(abs(v-ref[key][k])<1e-11 for k,v in aggregate[ours].items())
    rec=r(ROOT/"records/continuations.json");assert len(rec)==40
    quality={}
    for tag in ["inline","chat_closed"]:
        zz=[k[tag] for k in rec]
        quality[tag]={k:sum(bool(z[k]) for z in zz) for k in ("immediate_eos","complete_answer","content_cjk","content_latin","cap64","roles")}
        quality[tag].update(repeated_tool=sum(z["more_calls"]>0 for z in zz),new_tokens_after_tool=sum(z["tokens"] for z in zz),
                            mixed_script=sum(z["content_cjk"] and z["content_latin"] for z in zz),
                            only_cjk=sum(z["content_cjk"] and not z["content_latin"] for z in zz),
                            only_latin=sum(z["content_latin"] and not z["content_cjk"] for z in zz))
    contrasts={}
    for tag in ["direct","inline"]:
        a=answers[tag];b=answers["chat_closed"]
        contrasts["chat_closed_minus_"+tag]=dict(mR_pp=100*(aggregate["chat_closed"]["mR"]-aggregate[tag]["mR"]),
                     AB=int(b.sum()-a.sum()),gain=int((~a&b).sum()),loss=int((a&~b).sum()),
                     simultaneous=aggregate["chat_closed"]["pair_wordings_correct"]-aggregate[tag]["pair_wordings_correct"])
    full.save(dest/"summary.json",dict(conditions=aggregate,contrasts=contrasts,tool_continuation_quality=quality,
                  human_language_proxy="Presence of CJK ideographs/Latin letters after XML tags are removed. EOS excluded from accidental role symbols at the normal terminal position.",
                  historical_inputs={k:full.sha(fp) for k,fp in paths.items()}))
    print((dest/"summary.json").read_text(),flush=True)
if __name__=="__main__":main()
