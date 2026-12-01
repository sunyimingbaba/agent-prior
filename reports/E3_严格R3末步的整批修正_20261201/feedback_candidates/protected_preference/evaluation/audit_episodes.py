"""Verify the observed heldout token path, captured images, and native score for each decoded row."""
import hashlib
import json
from pathlib import Path
import sys
import torch

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT.parent
HOME=BASE/'strict_full40_20261201'
SRC=ROOT/'holdout/runs'


def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def read(p):return json.loads(p.read_bytes())
def load(p):return torch.load(p,weights_only=True,map_location='cpu')


def main():
    torch.set_num_threads(1)
    decision=read(ROOT/'endpoint_comparison.json')
    hashes=decision['sha256']
    train=read(ROOT/'training_seal.json')
    assert train['pairs']==sha(ROOT/'pairs.json') and train['protocol']==sha(ROOT/'事前协议.md')
    fixed=HOME/'decode/runs/rank'
    rows=read(fixed/'roster.json')
    assert len(rows)==len({r['rgb'] for r in rows})==len({r['image'] for r in rows})==200
    assert all(r['split']=='train' for r in rows)
    roster=read(BASE/'greedy_joint_rank40/inputs/roster.json')['rows']
    train_pixels={r['rgb_sha256'] for r in roster}
    assert train_pixels.isdisjoint(r['rgb'] for r in rows)
    protocol=read(ROOT/'pairs.json')
    assert {r['rgb'] for r in protocol['pairs']}<=train_pixels
    from transformers import AutoTokenizer
    tokenizer=AutoTokenizer.from_pretrained('/private/AGSE_E1_20261110/legacy/assets/models/Qwen2.5-VL-7B-Instruct',local_files_only=True)
    sys.path.insert(0,str(BASE/'feedback_candidates40_20261201/code'))
    from quality import classify
    cert={}
    for arm in ('rank','protected'):
        directory=SRC/arm; model=ROOT/'models'/arm
        assert sha(model/'adapter/adapter_model.safetensors')==read(model/'complete.json')['final']==hashes[arm]
        if decision['unique_decode_source'][arm]!=arm:
            raise ValueError('Matching weights require verification against the explicitly registered reused source')
        manifest=read(directory/'manifest.json')
        assert manifest['training_seal']==sha(ROOT/'training_seal.json') and manifest['comparison']==sha(ROOT/'endpoint_comparison.json')
        assert manifest['proof']==sha(model/'complete.json') and manifest['roster']==sha(directory/'roster.json') and read(directory/'roster.json')==rows
        assert manifest['quality']==sha(BASE/'feedback_candidates40_20261201/code/quality.py')
        assert manifest['script']==sha(ROOT/'holdout/code/decode.py')
        arm_cp=read(directory/'complete.json')
        assert arm_cp['images']==200 and arm_cp['lock']==sha(directory/'manifest.json')
        for panel in ('110','66','24'):
            subset=[r for r in rows if r['panel']==panel];n=int(panel);assert len(subset)==n
            folder=directory/'records'/panel;feat=directory/'features'/panel
            features=load(feat/'features.pt')
            assert features['adapter']==hashes[arm] and features['images']==[r['image'] for r in subset]
            cp=read(folder/'complete.json')
            assert arm_cp['panels'][panel]==sha(folder/'complete.json') and cp['adapter']==hashes[arm]
            processed=[]
            for i,r in enumerate(subset):
                name=r['image'];path=folder/(name+'.pt');raw=load(path)
                assert raw['rgb']==r['rgb'] and raw['image']==name and raw['panel']==panel
                assert raw['adapter']==hashes[arm] and raw['greedy_episodes']==1 and raw['lock']==arm_cp['lock']
                assert raw['first_input_ids_sha256']==hashlib.sha256(raw['prefix_ids'][0].contiguous().numpy().tobytes()).hexdigest()
                acts=raw['actions'];quality=raw['quality'];calls=raw['calls']
                assert 1<=len(acts)<=3 and all(acts) and all(a==r['feedback'] for a in calls)
                assert len(raw['prefix_ids'])==len(acts)
                assert isinstance(raw['pixel_values_sha256'],str) and len(raw['pixel_values_sha256'])==64
                assert raw['prior'].shape==(3584,) and torch.isfinite(raw['prior']).all()
                assert raw['grid'].numel()>0
                assert len(calls)==len(acts)-1
                score_row_hash=sha(path)
                assert score_row_hash==cp['images'][name]
                assert quality==classify(tokenizer,acts,raw['feedback_consumed'],[151645,151643])
                nonempty=bool(tokenizer.decode(acts[-1],skip_special_tokens=True).strip())
                is_eos=(len(acts[0])==1 and int(acts[0][0]) in (151643,151645))
                readable=quality['category'] in ('readable_answer','readable_plain')
                assert not readable or nonempty
                if is_eos:assert not calls and not nonempty
                processed.append(dict(image=name,rgb=r['rgb'],record_sha256=score_row_hash,first_eos=is_eos,tool_used=bool(raw['controller_calls']),
                     final_nonempty=nonempty,readable_final=readable,first_token=int(acts[0][0]),rounds=len(acts),
                     visual_sha256=hashlib.sha256(features['features'][i].view(torch.uint8).numpy().tobytes()).hexdigest()))
            tag=ROOT/'evaluation/verified'/arm/panel
            tag.mkdir(parents=True,exist_ok=True)
            detail=tag/'behavior_checked.json'
            detail.write_text(json.dumps(processed,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
            cert[arm,panel]=dict(behavior=sha(detail),features=sha(feat/'features.pt'),
                                 panel_completion=sha(folder/'complete.json'),feature_completion=sha(feat/'complete.json'))
    out=ROOT/'evaluation/verified/complete.json'
    out.write_text(json.dumps(dict(training_seal=sha(ROOT/'training_seal.json'),pairs=train['pairs'],protocol=train['protocol'],
         roster=sha(fixed/'roster.json'),endpoint_sha256=hashes,arm_completion={a:sha(SRC/a/'complete.json') for a in ('rank','protected')},
         panels={a:{p:cert[a,p] for p in ('110','66','24')} for a in ('rank','protected')},images=200,arm_images=400,
         scorer=sha(Path(__file__))),indent=2)+'\n')


if __name__=='__main__':main()
