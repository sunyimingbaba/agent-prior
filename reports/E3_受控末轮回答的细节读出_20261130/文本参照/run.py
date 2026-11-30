from pathlib import Path
from collections import defaultdict
import sys
import json
import numpy as np
import torch

ROOT=Path(__file__).resolve().parent
REPORTS=ROOT.parents[1]
ENGINE=next(REPORTS.glob("E3_仅据图像*/semantic_fusion"))
sys.path.insert(0,str(ENGINE))
from encode import TextReader,CheckpointCallback,BackboneCallback,inference,clip,sha,ASSETS,REPO

@torch.inference_mode()
def main():
    old=json.loads((ENGINE/"原生文本编码校验.json").read_bytes())
    ckpt=ASSETS/"experiment_archive_2026-09/checkpoints/ucm_main_domain_tool.ckpt"
    assert sha(ckpt)==old["checkpoint"]
    with torch.serialization.safe_globals([(CheckpointCallback,'pytorch_lightning.callbacks.model_checkpoint.ModelCheckpoint'),
                                          (BackboneCallback,'__main__.MyBackboneFinetuning')]):
        data=torch.load(ckpt,map_location="cpu",weights_only=True,mmap=True)
    length=77-data["hyper_parameters"]["config"]["prompt_length"]
    model=TextReader(data["state_dict"]).float().eval()
    fw=inference(REPO/"CUP/vilt/modules/vilt_module.py")
    gallery=torch.load(REPORTS/"E3-2_UCM与RSITMD独立复验_20261124/results/ucm_text.pt",weights_only=True)
    control=(fw(model,gallery["native_tokens"][:8])["text_feats"]-gallery["native"][:8]).abs().max().item()
    assert control<1e-4
    def encode_all(sentences):
        tokens=clip.tokenize(sentences,context_length=length,truncate=False)
        return torch.cat([fw(model,b)["text_feats"] for b in tokens.split(16)]).double()
    out={}
    paths={"98":next(REPORTS.glob("E3_双收益回答对*/validation98/fresh98/inputs")),
           "118":next(REPORTS.glob("E3_困难奖励跨图跨措辞校准*/followup_pool/inputs"))}
    for tag,folder in paths.items():
        vec=torch.load(folder/"vectors.pt",weights_only=True)
        rows=json.loads((folder/"rows.json").read_bytes())
        all_a=sorted({txt for r in rows for txt in r["A"]})
        reference=dict(zip(all_a,encode_all(all_a),strict=True))
        gap=max((reference[txt]-vec[r["image"]][j]).abs().max().item() for r in rows for j,txt in enumerate(r["A"]))
        assert gap<1e-4
        answers=["<answer>"+r["captions"][0]+" "+x+"</answer>" for r in rows for x in r["A"]]
        vs=encode_all(answers).reshape(len(rows),2,-1)
        pairs=defaultdict(list)
        for r,x in zip(rows,vs,strict=True):
            sim=(x @ vec[r["image"]].double().T).numpy()
            truth=sim[:,::2]>sim[:,1::2]
            pairs[r["pair"]].append([truth[:,2:4].mean(axis=1),truth[:,4:6].mean(axis=1)])
        assert all(len(v)==2 for v in pairs.values())
        values=np.array([np.mean(pairs[k],axis=0) for k in sorted(pairs)])
        n=len(values)
        draws=np.random.default_rng(281128).multinomial(n,[1/n]*n,size=20000)
        result={}
        for j,key in enumerate(("DE","FG")):
            levels=values[:,j,:]
            diff=levels[:,0]-levels[:,1]
            result[key]=dict(correct=levels[:,0].mean(),opposite=levels[:,1].mean(),delta=diff.mean(),interval=np.quantile(draws@diff/n,[.025,.975]).tolist())
        out[tag]=dict(images=len(rows),scores=result,max_A_vector_error=gap,text_features_sha256=sha(folder/"vectors.pt"))
    (ROOT/"结果.json").write_text(json.dumps(dict(panels=out,checkpoint=old["checkpoint"],max_gallery_vector_error=control,
            complete_answers=432,truncated=0,program=sha(Path(__file__)),protocol=sha(ROOT/"口径.md")),ensure_ascii=False,indent=2)+"\n")
if __name__=="__main__":
    torch.set_num_threads(3)
    main()
