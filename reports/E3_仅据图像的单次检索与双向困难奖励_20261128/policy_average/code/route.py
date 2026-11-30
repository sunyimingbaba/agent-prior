"""Bind the original image-only decoder to one merged adapter and verify the actual PEFT scales."""
import inspect,shutil,sys
from pathlib import Path
from importlib.util import spec_from_file_location,module_from_spec
from common import ROOT,read,dump,sha
OLD=ROOT.parent/'image_only'
spec=spec_from_file_location('unmodified_decoder',OLD/'code/predict.py');decoder=module_from_spec(spec);spec.loader.exec_module(decoder)
def pinned():
    pin=read(ROOT/'inputs/merge_lock.json')
    assert all(sha(ROOT/f)==h for f,h in pin['files'].items())
    assert all(sha(OLD/f)==h for f,h in pin['common'].items())
    new={}
    v=read(ROOT/'inputs/权重核查_remote.json')
    for arm in ('r2','strict'):
        src=ROOT/'models'/arm;cp=read(src/'complete.json')
        assert cp['lock']==sha(ROOT/'inputs/merge_lock.json') and v['models'][arm]['adapter']==sha(src/'adapter/adapter_model.safetensors')==cp['final']
        assert cp['config']==sha(src/'adapter/adapter_config.json') and v['models'][arm]['modules']==292
        new[arm]=dict(adapter=cp['final'],source=cp['sources'],rank=64)
    oldserver=read(OLD/'inputs/server_lock.json');old=read(OLD/'inputs/manifest.json')
    assert v['base']['path']==str(Path(pin['config']['base_model_name_or_path']).resolve())
    manifest=dict(query=old['query'],weight_lock=sha(ROOT/'inputs/merge_lock.json'),policies=new,
         old_roster=sha(OLD/'inputs/roster.json'),weight_checks=sha(ROOT/'inputs/权重核查_remote.json'),source_single_output=pin['previous_per_image'])
    f=ROOT/'inputs/manifest.json'
    if f.exists():assert read(f)==manifest
    else:dump(f,manifest)
    if not (ROOT/'feedback_verified.json').exists():shutil.copyfile(OLD/'feedback_verified.json',ROOT/'feedback_verified.json')
    assert sha(ROOT/'feedback_verified.json')==oldserver['feedback']
    server=dict(oldserver,manifest=sha(f),old_server=sha(OLD/'inputs/server_lock.json'))
    f=ROOT/'inputs/server_lock.json'
    if f.exists():assert read(f)==server
    else:dump(f,server)
    return manifest,read(ROOT/'inputs/roster.json')
orig=decoder.policy
def checked(src):
    m,p=orig(src);mods={}
    for n,layer in m.named_modules():
        if not hasattr(layer,'lora_A') or 'default' not in layer.lora_A:continue
        assert layer.r['default']==64 and layer.lora_alpha['default']==64 and layer.scaling['default']==1.
        assert not layer.training and layer.lora_A['default'].weight.shape[0]==64 and layer.lora_B['default'].weight.shape[1]==64
        mods[n]=float(layer.scaling['default'])
    assert len(mods)==292
    cfg=m.peft_config['default'];assert str(cfg.base_model_name_or_path)==read(ROOT/'inputs/merge_lock.json')['config']['base_model_name_or_path']
    dump(ROOT/'inputs'/('运行模块_'+src.name+'.json'),dict(adapter=sha(src/'adapter/adapter_model.safetensors'),actual_scales=mods,base=cfg.base_model_name_or_path,model_loader=sha(Path(inspect.getfile(orig)))))
    return m,p
if __name__=='__main__':
    decoder.ROOT=ROOT;decoder.weights=lambda tag:ROOT/'models'/tag;decoder.locked=pinned;decoder.policy=checked
    if sys.argv[1]=='verify':pinned()
    else:decoder.generate(sys.argv[1])
