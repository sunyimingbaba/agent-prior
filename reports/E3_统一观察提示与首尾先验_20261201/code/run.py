"""Evaluate the predeclared image-only prompt with a single archived episode per image."""
import hashlib
import importlib.util
import inspect
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import torch

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT.parent
OLDER = BASE / 'joint_extended40_20261130'
NEW_QUERY = ('Describe this remote sensing image in one short English sentence. '
             'Name the main scene and include a visible direction, count, or relative position if you can determine it.')
STRICT_SHA = '9a9fbe8faf472d0091b14da48357daeebde07409a810b427eddf092a992fb266'
PANELS = {'train40': ('train40',), 'holdout': ('110', '66', '24'), 'official': ('official',)}


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def digest_tensor(value):
    return hashlib.sha256(value.cpu().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


def records(stage, read, sha, proof):
    strict = OLDER / 'decode/runs/strict'
    stable = read(strict / 'inputs/manifest.json', proof['manifest'])
    historic = read(strict / 'roster.json', stable['roster'])
    feedback = read(strict / 'feedback_verified.json', proof['feedback'])['checks']
    if stage == 'train40':
        train_path = BASE / 'paired_rank20_20261201/inputs/roster.json'
        rows = read(train_path)
        assert sha(train_path) == read(OLDER/'models/strict/complete.json')['train']
        return [dict(image=r['image'],rgb=r['rgb_sha256'],row=r['row'],split=r['split'],panel='train40',
                     feedback=r['feedback'],source=r['source_record_sha256']) for r in rows['rows']]
    selected = [r for r in historic if r['panel'] in PANELS[stage]]
    assert len(selected) == (200 if stage == 'holdout' else 210)
    assert len({r['rgb'] for r in selected}) == len(selected)
    for row in selected:
        assert row['feedback'] == feedback[row['rgb']]['feedback']
    return selected


def predict(model, proc, image, row, decoder, bridge, original, quality):
    class PromptObserver:
        def apply_chat_template(self, messages, **kwargs):
            answer = proc.apply_chat_template(messages, **kwargs)
            if not hasattr(self, 'template'):
                assert messages[-1]['content'] == [{'type':'image'},{'type':'text','text':'查询文本: '+NEW_QUERY}]
                self.template = answer
            return answer

        def __getattr__(self, key):
            return getattr(proc, key)

        def __call__(self, *args, **kwargs):
            values = proc(*args, **kwargs)
            if not hasattr(self, 'ids'):
                assert kwargs['text'] == [self.template]
                self.ids = digest_tensor(values.input_ids)
            return values

    observer = PromptObserver()
    config = SimpleNamespace(QUERY=NEW_QUERY)
    closed = bridge.ClosedFeedback
    tmpl_hook = closed.apply_chat_template

    def prompt_hook(self, messages, **kwargs):
        if not hasattr(config, 'TEMPLATE'):
            rendered = self.proc.apply_chat_template(messages, **kwargs)
            config.TEMPLATE = hashlib.sha256(rendered.encode()).hexdigest()
            actual = self.proc(text=[rendered], images=[image], return_tensors='pt')
            config.TOKEN = digest_tensor(actual.input_ids)
        return tmpl_hook(self, messages, **kwargs)

    first_state = []
    generate = model.generate
    def save_first_state(**kwargs):
        result = generate(**kwargs)
        if not first_state:
            first_state.append(result.hidden_states[0][-1][0,-1].float().cpu())
        return result

    closed.apply_chat_template = prompt_hook
    model.generate = save_first_state
    try:
        outcome = bridge.episode(model, observer, image, row, decoder, config, quality)
    finally:
        model.generate = generate
        closed.apply_chat_template = tmpl_hook
    assert len(first_state)==1 and outcome['actual_query']==NEW_QUERY and outcome['greedy_episodes']==1
    assert observer.ids == outcome['first_input_ids_sha256'] == digest_tensor(outcome['prefix_ids'][0])
    assert outcome['pixel_values_sha256']==original
    outcome['first_hidden']=first_state[0]
    return outcome


@torch.inference_mode()
def main(stage):
    lock = ROOT / 'lock.json'
    registry = load_module('historical_archive',OLDER/'decode/run.py')
    read,sha,record=registry.read,registry.sha,registry.record
    parms=read(lock)
    assert parms['query']==NEW_QUERY
    for filename, sig in parms['files'].items():
        assert sha(ROOT/filename)==sig, filename
    for filename, sig in parms['external'].items():
        assert sha(BASE/filename)==sig, filename
    strict_dir=OLDER/'models/strict'
    assert sha(strict_dir/'adapter/adapter_model.safetensors')==STRICT_SHA
    strict_records=OLDER/'decode/runs/strict'
    proof=read(strict_records/'inputs/server_lock.json')
    decoder=load_module('historic_decoder',registry.CANONICAL)
    assert all(sha(Path(inspect.getfile(f))) == proof['functions'][f.__name__] for f in
               (decoder.greedy,decoder.policy,decoder.reader,decoder.setup))
    bridge=load_module('closed_messages',BASE/'protected_preference40_20261201/holdout/code/decode.py')
    quality=load_module('quality',BASE/'feedback_candidates40_20261201/code/quality.py')
    decoder.setup()
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False
    assert os.environ['CUBLAS_WORKSPACE_CONFIG']==':4096:8'
    torch.set_num_threads(2)
    model,proc=decoder.policy(strict_dir)
    assert not any(p.requires_grad for p in model.parameters())
    assert bridge.param_digest(model)==read(OLDER/'models/strict/steps.json')[-1]['after_weights']
    rows=records(stage, read, sha, proof)
    tables={split:decoder.table(split) for split in {row['split'] for row in rows}}
    for split in tables:
        name=f'ucm_caption_karpathy_label_{split}.arrow'
        assert sha(decoder.ASSETS/'ucm'/name)==proof['arrows'][split]
    train_baseline=BASE/'strict_full40_20261201/evidence/start'
    baseline={}
    if stage=='train40':
        assert sha(train_baseline/'greedy.pt')==read(train_baseline/'metrics.json')['greedy_sha256']
        baseline={r['image']:r for r in torch.load(train_baseline/'greedy.pt',weights_only=True,map_location='cpu')}
    output=ROOT/stage
    record(output/'source.json',dict(adapter=STRICT_SHA,lock=sha(lock),rows=rows))
    hot,cold=decoder.reader().eval(),decoder.reader().eval()
    prepared=False
    results=[]
    hashes={}
    for idx,row in enumerate(rows):
        name,panel=row['image'],row['panel']
        is_train=stage=='train40'
        image=decoder.pixels(tables[row['split']],row)
        if is_train:
            origin=baseline[name]
            old_prior=origin['hidden']
            old_visual=origin['visual']
            archive_dir=BASE/'image_only_candidates_20261130/records'
            candidates=[f for p in ('98','118') if (f:=archive_dir/p/(name+'.pt')).is_file()]
            assert len(candidates)==1 and sha(candidates[0])==row['source']
            pixel=torch.load(candidates[0],weights_only=True,map_location='cpu')['pixel_values']
        else:
            source=strict_records/'records/strict'/panel
            index=read(source/'complete.json')
            fp=source/(name+'.pt')
            assert sha(fp)==index['images'][name]
            origin=torch.load(fp,weights_only=True,map_location='cpu')
            assert origin['actions'] in ([[151645]],[[151643]]) and origin['rgb']==row['rgb'] and origin['adapter']==STRICT_SHA
            old_prior,old_visual=origin['prior'],origin['v']
            # Compare pixels before generation using the same original decoder.
            pixel=None
        trace=output/'records'/(name+'.pt')
        if trace.is_file():
            item=torch.load(trace,weights_only=True,map_location='cpu')
            assert item['row']==row and item['lock']==sha(lock)
        else:
            if pixel is None:
                pixel=digest_tensor(proc.image_processor(images=[image],return_tensors='pt').pixel_values)
            item=predict(model,proc,image,row,decoder,bridge,pixel,quality)
            item.update(row=row,lock=sha(lock))
            decoder.savept(trace,item)
        x=decoder.TRANS(image)[None].cuda()
        if not prepared:
            for _ in range(5):
                hot(x,old_prior[None].float().cuda())
            prepared=True
        reader=cold if idx==0 else hot
        with torch.jit.optimized_execution(idx!=0):
            replay=reader(x,old_prior[None].float().cuda())[0].cpu()
            assert torch.allclose(replay,old_visual,atol=5e-8,rtol=0),name
            first=reader(x,item['first_hidden'][None].float().cuda())[0].cpu()
            terminal=reader(x,item['prior'][None].float().cuda())[0].cpu()
        hashes[name]=sha(trace)
        results.append(dict(image=name,panel=panel,baseline=old_visual,first=first,terminal=terminal,
                            quality=item['quality'],actions=item['actions']))
        if (idx+1)%10==0:
            print(stage,idx+1,flush=True)
    decoder.savept(output/'results.pt',results)
    record(output/'complete.json',dict(records=hashes,features=sha(output/'results.pt'),sources=sha(output/'source.json')))


if __name__=='__main__':
    main(sys.argv[1])
