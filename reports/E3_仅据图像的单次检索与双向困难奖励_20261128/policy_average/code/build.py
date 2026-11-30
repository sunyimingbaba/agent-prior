"""Pin inputs and form the equal mixture of effective updates without multiplying dense B and A."""
from pathlib import Path
import os,sys
import torch
from safetensors import safe_open
from safetensors.torch import save_file
from common import ROOT,read,dump,sha,canonical
PHASE=ROOT.parent;TRAIN=PHASE/'first_round';INFER=PHASE/'image_only'
STORE=Path('/Users/botlv/cup-deploy-assets/e3-image-only-pair-reward-20261128/policy_average/models')
def create():
    history=read(TRAIN/'audit/权重备份核对.json')
    sources=Path(history['path']);allconfigs={};weights={}
    for s in 'ab':
        for arm in ('r2','strict'):
            tag=s+'_'+arm;f=sources/tag/'adapter/adapter_model.safetensors';c=f.with_name('adapter_config.json');proof=TRAIN/'models'/tag/'complete.json'
            cp=read(proof);assert sha(f)==cp['final']==history['models'][tag]['final'] and cp['steps']==24
            assert sha(c)==history['models'][tag]['files']['adapter/adapter_config.json'] and cp['scores']==sha(TRAIN/'models'/tag/'steps.json')
            weights[tag]=dict(adapter=cp['final'],source_proof=sha(proof),config=sha(c),initial=cp['initial']);allconfigs[tag]=canonical(read(c))
    cfg=allconfigs['a_r2'];assert all(c==cfg for c in allconfigs.values())
    assert (cfg['r'],cfg['lora_alpha'],cfg['bias'],cfg['peft_type'],cfg['inference_mode'])==(32,64,'none','LORA',True)
    assert not any(cfg[k] for k in ('use_rslora','use_dora','fan_in_fan_out','modules_to_save','alpha_pattern','rank_pattern'))
    roster=ROOT/'inputs/roster.json'
    if not roster.exists():roster.write_bytes((INFER/'inputs/roster.json').read_bytes())
    assert sha(roster)==sha(INFER/'inputs/roster.json')
    files=['事前口径.md','inputs/roster.json','code/common.py','code/build.py','code/verify.py','code/route.py','code/run.sh','code/score.py']
    frozen=dict(config=cfg,policies=weights,weight_fractions=[.5,.5],original_scaling=2.,new_scaling=1.,rank=64,
       files={f:sha(ROOT/f) for f in files},common={f:sha(INFER/f) for f in ('code/predict.py','code/score.py','inputs/manifest.json','inputs/server_lock.json','inputs/roster.json','feedback_verified.json')},
       previous_per_image=sha(TRAIN/'evaluation/results/逐图指标.jsonl.gz'),previous_summary=sha(TRAIN/'evaluation/results/单次检索.json'))
    path=ROOT/'inputs/merge_lock.json'
    if path.exists():assert read(path)==frozen
    else:dump(path,frozen)
    return sources,frozen
def build(sources,cfg,arm):
    dest=STORE/arm
    dest.mkdir(parents=True,exist_ok=True);d=dest/'adapter';d.mkdir(exist_ok=True)
    small=ROOT/'models'/arm; (small/'adapter').mkdir(parents=True,exist_ok=True)
    target=d/'adapter_model.safetensors'
    merged_cfg=dict(cfg['config'],r=64)
    if (small/'complete.json').exists():
        cp=read(small/'complete.json');assert sha(target)==cp['final'] and sha(d/'adapter_config.json')==cp['config'] and cp['lock']==sha(ROOT/'inputs/merge_lock.json')
        return
    handles=[safe_open(sources/(s+'_'+arm)/'adapter/adapter_model.safetensors',framework='pt',device='cpu') for s in 'ab']
    h0,h1=handles;keys=h0.keys();assert keys==h1.keys()
    mods=sorted({k.rsplit('.lora_',1)[0] for k in keys})
    assert len(keys)==2*len(mods)==584
    out={}
    for name in mods:
        assert name.split('.')[-1] in cfg['config']['target_modules']
        akey=name+'.lora_A.weight';bkey=name+'.lora_B.weight'
        a0,b0=h0.get_tensor(akey),h0.get_tensor(bkey);a1,b1=h1.get_tensor(akey),h1.get_tensor(bkey)
        assert a0.shape==a1.shape and b0.shape==b1.shape and a0.shape[0]==b0.shape[1]==32
        assert all(x.dtype==torch.float32 and torch.isfinite(x).all() for x in (a0,a1,b0,b1))
        out[akey]=torch.cat((a0,a1),dim=0).contiguous();out[bkey]=torch.cat((b0,b1),dim=1).contiguous()
    tmp=d/'adapter_model.part';save_file(out,str(tmp),metadata={'format':'pt'});tmp.replace(target)
    dump(d/'adapter_config.json',merged_cfg);(small/'adapter/adapter_config.json').write_bytes((d/'adapter_config.json').read_bytes())
    cp=dict(method='equal exact LoRA update mixture',arm=arm,lock=sha(ROOT/'inputs/merge_lock.json'),sources=[cfg['policies'][s+'_'+arm]['adapter'] for s in 'ab'],
            final=sha(target),bytes=target.stat().st_size,modules=len(mods),config=sha(d/'adapter_config.json'))
    dump(small/'complete.json',cp);dump(dest/'complete.json',cp)
if __name__=='__main__':
    torch.set_num_threads(1)
    paths,pin=create()
    for name in ('r2','strict'):build(paths,pin,name)
