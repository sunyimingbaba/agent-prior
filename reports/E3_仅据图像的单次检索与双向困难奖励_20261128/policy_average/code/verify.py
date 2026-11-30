"""Verify all persisted factors and independent random input responses against both source adapters."""
from pathlib import Path
import platform,sys
import torch
from safetensors import safe_open
from common import ROOT,read,dump,sha,canonical
def main(mode):
    lock=read(ROOT/'inputs/merge_lock.json');remote=(mode=='remote')
    if remote:
        sources=ROOT.parent/'first_round/models'; dest=ROOT/'models'
    else:
        store=Path('/Users/botlv/cup-deploy-assets/e3-image-only-pair-reward-20261128')
        sources=store/'first_round/models';dest=store/'policy_average/models'
    assert all(sha(ROOT/f)==h for f,h in lock['files'].items())
    gen=torch.Generator(device='cpu');gen.manual_seed(281128)
    results={}
    for arm in ('r2','strict'):
        p=dest/arm/'adapter';cp=read(ROOT/'models'/arm/'complete.json')
        merged=safe_open(str(p/'adapter_model.safetensors'),framework='pt');assert sha(p/'adapter_model.safetensors')==cp['final']
        mc=canonical(read(p/'adapter_config.json'));assert dict(mc,r=32)==lock['config'] and mc['r']==64
        raw=[]
        for seed in 'ab':
            d=sources/(seed+'_'+arm)/'adapter'
            assert canonical(read(d/'adapter_config.json'))==lock['config'] and sha(d/'adapter_model.safetensors')==lock['policies'][seed+'_'+arm]['adapter']
            raw.append(safe_open(str(d/'adapter_model.safetensors'),framework='pt'))
        parts={k.rsplit('.lora_',1)[0] for k in merged.keys()}
        assert set(merged.keys())==set(raw[0].keys())==set(raw[1].keys()) and len(parts)==cp['modules']==292
        maximum=0.;maxrelative=0.;per={}
        for n in sorted(parts):
            ak=n+'.lora_A.weight';bk=n+'.lora_B.weight'
            am=merged.get_tensor(ak);bm=merged.get_tensor(bk)
            factors=[(h.get_tensor(ak),h.get_tensor(bk)) for h in raw]
            for i,(a,b) in enumerate(factors):
                assert torch.equal(am[i*32:(i+1)*32],a) and torch.equal(bm[:,i*32:(i+1)*32],b)
            # independent FP64 evaluations of each effective low-rank update on 3 deterministic random inputs per module
            x=torch.randn(3,am.shape[1],generator=gen,dtype=torch.float64)
            ratio=mc['lora_alpha']/mc['r']; assert ratio==1. and 2.*.5==ratio
            ref=.5*sum((x@a.double().T)@b.double().T*(lock['config']['lora_alpha']/lock['config']['r']) for a,b in factors)
            actual=((x@am.double().T)@bm.double().T)*ratio
            err=float((actual-ref).abs().max()); rel=err/max(float(ref.abs().max()),1e-30)
            assert torch.allclose(actual,ref,rtol=1e-11,atol=1e-13),(n,err)
            maximum=max(maximum,err);maxrelative=max(maxrelative,rel)
            per[n]=dict(shape_A=list(am.shape),shape_B=list(bm.shape),max_absolute_error=err)
        results[arm]=dict(adapter=cp['final'],modules=len(parts),targets=sorted({n.split('.')[-1] for n in parts}),input_vectors=3*len(parts),
            bitwise_equal_source_blocks=4*len(parts),original_scale=2.,new_scale=1.,maximum_absolute_error=maximum,maximum_relative_to_largest_module_output=maxrelative,by_module=per)
    base=None
    if remote:
        directory=Path(lock['config']['base_model_name_or_path'])
        index=read(directory/'model.safetensors.index.json')
        files=set(index['weight_map'].values())|{'model.safetensors.index.json','config.json','generation_config.json','preprocessor_config.json','tokenizer_config.json','chat_template.json'}
        base=dict(path=str(directory.resolve()),files={n:sha(directory/n) for n in sorted(files)})
    dump(ROOT/'inputs'/('权重核查_'+mode+'.json'),dict(torch=str(torch.__version__),machine=platform.machine(),source_config=lock['config'],base=base,models=results))
if __name__=='__main__':
    torch.set_num_threads(1);main(sys.argv[1])
