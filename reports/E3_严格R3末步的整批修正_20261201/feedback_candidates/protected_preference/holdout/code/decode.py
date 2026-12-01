"""One free greedy episode per held-out training image, with actual feedback in a user turn."""
import argparse
from collections import Counter
import hashlib
from importlib.util import module_from_spec, spec_from_file_location
import inspect
import os
from pathlib import Path
from types import SimpleNamespace

import torch

HERE = Path(__file__).resolve().parent
OUT = HERE.parent
ROOT = OUT.parent
BASE = ROOT.parent
OLD = BASE / 'strict_full40_20261201/decode/runs/rank'
STRICT = BASE / 'joint_extended40_20261130/decode/runs/strict/records/strict'
ARCHIVER = BASE / 'joint_extended40_20261130/decode/run.py'
QUALITY = BASE / 'feedback_candidates40_20261201/code/quality.py'
START = '9a9fbe8faf472d0091b14da48357daeebde07409a810b427eddf092a992fb266'
OLD_LOCK = 'a9f61a2c1a1fcc130a6a65e656073e00e02b20f7743d8817d6f2f2dae65da2bc'
PANELS = {'110':110, '66':66, '24':24}
STRICT_PROOF = {
    '110':'a5f88238f054acc5d1a1bbcce6b6c81c82d384d72932868998548f90fd1044ae',
    '66':'09a9a36adb92b125b5b8d5e427ded77fd31287295f997f4f1c622dfd3e29a86b',
    '24':'17fe73123cb2a059cb844f5dfe92cd2e447b043c5f98a36ef2caa83ee6d516ad',
}


def module(name, path):
    spec = spec_from_file_location(name, path)
    obj = module_from_spec(spec)
    spec.loader.exec_module(obj)
    return obj


def tensor_bytes(value):
    return value.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()


def param_digest(model):
    h = hashlib.sha256()
    for name, param in model.named_parameters():
        if '.lora_' in name:
            h.update(name.encode())
            h.update(tensor_bytes(param))
    return h.hexdigest()


def load(path):
    return torch.load(path, map_location='cpu', weights_only=True)


class ClosedFeedback:
    """Only replace the actual controller's inline feedback suffix. Capture every prefix used."""
    def __init__(self, proc, image, row, archives):
        self.proc = proc
        self.image = image
        self.feedback = row['feedback']
        self.a = archives
        self.history = None
        self.context = None
        self.first_ids = None
        self.pixel_sha = None
        self.grid = None
        self.actions = []
        self.prefixes = []
        self.dispatched_text = []

    def __getattr__(self, name):
        return getattr(self.proc, name)

    def apply_chat_template(self, messages, **kwargs):
        assert self.history is None and kwargs == dict(tokenize=False, add_generation_prompt=True)
        assert messages[-1]['content'] == [{'type':'image'}, {'type':'text','text':'查询文本: '+self.a.QUERY}]
        assert messages[2]['content'] == '<tool_call>scene_classify</tool_call>' and messages[3]['role'] == 'user'
        self.history = list(messages)
        rendered = self.proc.apply_chat_template(messages, **kwargs)
        assert hashlib.sha256(rendered.encode()).hexdigest() == self.a.TEMPLATE
        return rendered

    def __call__(self, *args, **kwargs):
        if self.first_ids is None:
            data = self.proc(*args, **kwargs)
            assert len(kwargs['images']) == 1
            self.first_ids = data.input_ids.clone()
            self.context = self.first_ids
            self.pixel_sha = hashlib.sha256(tensor_bytes(data.pixel_values)).hexdigest()
            self.grid = data.image_grid_thw.clone()
            assert hashlib.sha256(tensor_bytes(self.first_ids)).hexdigest() == self.a.TOKEN
            return data
        assert len(self.actions) == len(self.dispatched_text) + 1
        action = self.proc.decode(self.actions[-1], skip_special_tokens=True)
        assert kwargs['text'] == [action+'\n<result>'+self.feedback+'</result>\n']
        self.history.extend([dict(role='assistant',content='<tool_call>scene_classify</tool_call>'),
                             dict(role='user',content='<result>'+self.feedback+'</result>')])
        rendered = self.proc.apply_chat_template(self.history, tokenize=False, add_generation_prompt=True)
        assert rendered.endswith('<|im_start|>user\n<result>'+self.feedback+'</result><|im_end|>\n<|im_start|>assistant\n')
        new = self.proc(text=[rendered], images=[self.image], return_tensors='pt')
        assert torch.equal(new.image_grid_thw,self.grid)
        assert hashlib.sha256(tensor_bytes(new.pixel_values)).hexdigest() == self.pixel_sha
        length = self.context.shape[1]
        assert torch.equal(new.input_ids[:, :length], self.context)
        suffix = new.input_ids[:,length:]
        self.context = new.input_ids.clone()
        self.dispatched_text.append(action)
        return SimpleNamespace(input_ids=suffix)


def episode(model, proc, image, row, decoder, archives, quality):
    history = ClosedFeedback(proc, image, row, archives)
    generate = model.generate
    def observe(**kwargs):
        assert kwargs['do_sample'] is False and kwargs['temperature'] == 1.0 and kwargs['max_new_tokens'] == 64
        assert kwargs['output_hidden_states'] and kwargs['return_dict_in_generate']
        ids = kwargs['input_ids'].cpu()
        assert torch.equal(ids, history.context) and torch.all(kwargs['attention_mask'] == 1)
        assert hashlib.sha256(tensor_bytes(kwargs['pixel_values'])).hexdigest() == history.pixel_sha
        assert torch.equal(kwargs['image_grid_thw'].cpu(),history.grid)
        history.prefixes.append(ids.clone())
        out = generate(**kwargs)
        history.actions.append(out.sequences[0,ids.shape[1]:].tolist())
        return out
    model.generate = observe
    try:
        prior, actions, controller_calls, _ = decoder.greedy(model,history,image,archives.QUERY,row['feedback'])
    finally:
        model.generate = generate
    assert actions == history.actions and len(actions) == len(history.prefixes) and 1 <= len(actions) <= 3
    assert prior.shape == (3584,) and torch.isfinite(prior).all()
    assert len(history.dispatched_text) == len(controller_calls)
    assert all(s == row['feedback'] for s in controller_calls)
    # The legacy controller also dispatches a request in its last budgeted round, if any.
    # Separate feedback actually consumed by a later assistant turn from this terminal request.
    used = len(actions)-1
    assert len(controller_calls) == used or (len(actions) == len(controller_calls) == 3)
    flags = [True]*used+[False]
    tag = quality.classify(proc, actions, flags, model.generation_config.eos_token_id)
    return dict(actions=actions, calls=controller_calls[:used], controller_calls=controller_calls,
                feedback_consumed=flags, feedback_call_texts=history.dispatched_text,
                prior=prior, quality=tag, prefix_ids=history.prefixes, grid=history.grid,
                pixel_values_sha256=history.pixel_sha, first_input_ids_sha256=archives.TOKEN,
                template=archives.TEMPLATE, actual_query=archives.QUERY, greedy_episodes=1)


@torch.inference_mode()
def main(arm, model_dir=None, proof_file=None):
    assert ROOT.name == 'protected_preference40_20261201' and (ROOT/'training.done').is_file()
    assert hashlib.sha256(ARCHIVER.read_bytes()).hexdigest() == '5102a99d95a3a15fd91665ad2dd37a566ddad5bb60140c8ab4b0015a701554d6'
    a = module('archive_registry',ARCHIVER)
    read, sha, record = a.read, a.sha, a.record
    historic = read(OLD/'inputs/server_lock.json',OLD_LOCK)
    manifest = read(OLD/'inputs/manifest.json',historic['manifest'])
    rows = read(OLD/'roster.json',manifest['roster'])
    feedback = read(OLD/'feedback_verified.json',historic['feedback'])['checks']
    assert Counter(r['panel'] for r in rows) == PANELS
    assert len(rows) == len({r['rgb'] for r in rows}) == len({r['image'] for r in rows}) == 200
    assert all(set(r) == {'image','row','rgb','panel','split','feedback'} for r in rows)
    assert all(r['split']=='train' and feedback[r['rgb']]['feedback']==r['feedback'] for r in rows)
    assert manifest['query'] == a.QUERY and sha(a.CANONICAL) == manifest['decoder']
    d = module('historic_single_episode',a.CANONICAL)
    quality_lock=read(BASE/'feedback_candidates40_20261201/lock.json')
    assert sha(QUALITY) == quality_lock['local']['code/quality.py']
    q = module('fixed_format_rules',QUALITY)
    for f in (d.greedy,d.policy,d.setup):
        assert sha(Path(inspect.getfile(f))) == historic['functions'][f.__name__]
    assert sha(d.ASSETS/'ucm/ucm_caption_karpathy_label_train.arrow') == historic['arrows']['train']

    folder = ROOT/'models'/arm
    if model_dir is not None: assert model_dir.resolve() == folder
    if proof_file is not None: assert proof_file.resolve() == folder/'complete.json'
    proof = read(folder/'complete.json')
    seal = read(ROOT/'training_seal.json')
    pairs = read(ROOT/'pairs.json',seal['pairs'])['pairs']
    steps = read(folder/'steps.json',proof['step_sha'])
    end = read(ROOT/'endpoint_comparison.json')
    assert proof['arm'] == arm and proof['steps'] == len(steps) == len(pairs)
    assert [s['step'] for s in steps] == list(range(1,len(pairs)+1))
    assert [(s['image'],s['chosen']) for s in steps] == [(p['image'],p[arm+'_chosen']) for p in pairs]
    assert proof['initial'] == START and proof['reference'] == sha(ROOT/'ref.json')
    assert steps[-1]['after_digest'] == proof['final_digest']
    assert sha(folder/'final_gaps.json') == proof['final_gaps']
    adapter = sha(folder/'adapter/adapter_model.safetensors')
    assert adapter == proof['final'] == end['sha256'][arm]
    assert end['unique_decode_source'][arm] == arm
    source = {p: read(STRICT/p/'complete.json',h) for p,h in STRICT_PROOF.items()}
    assert all(s['adapter']==START and s['query']==a.QUERY and s['template']==a.TEMPLATE for s in source.values())
    run = OUT/'runs'/arm
    record(run/'roster.json',rows)
    record(run/'manifest.json',dict(arm=arm, query=a.QUERY, template=a.TEMPLATE, adapter=adapter,
           proof=sha(folder/'complete.json'), script=sha(Path(__file__)), quality=sha(QUALITY),
           training_seal=sha(ROOT/'training_seal.json'), comparison=sha(ROOT/'endpoint_comparison.json'),
           old_decoder=manifest['decoder'], roster=sha(run/'roster.json'), historical_server_lock=OLD_LOCK,
           reference_strict=START,strict_panel_hashes=STRICT_PROOF,panels=PANELS))
    lock = sha(run/'manifest.json')
    assert os.environ['CUBLAS_WORKSPACE_CONFIG'] == ':4096:8'
    d.setup()
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False
    torch.set_num_threads(2)
    model,proc = d.policy(folder)
    assert not model.training and not any(p.requires_grad for p in model.parameters())
    assert param_digest(model)==proof['final_digest']
    assert list(model.generation_config.eos_token_id)==[151645,151643]
    table = d.table('train')
    hashes = {}
    stat = Counter()
    for panel,n in PANELS.items():
        out=run/'records'/panel
        out.mkdir(parents=True,exist_ok=True)
        files={}
        for r in (r for r in rows if r['panel']==panel):
            name=r['image']
            strict_sha=source[panel]['images'][name]
            old_path=STRICT/panel/(name+'.pt')
            assert sha(old_path) == strict_sha
            old=load(old_path)
            assert old['rgb']==r['rgb'] and old['adapter']==START and old['actions']==[[151645]] and not old['calls']
            assert old['image']==name and old['feedback']==r['feedback'] and old['first_input_ids_sha256']==a.TOKEN
            assert old['query']==old['actual_query']==a.QUERY and old['template']==a.TEMPLATE
            key=dict(**r, query=a.QUERY, arm=arm, lock=lock, adapter=adapter, strict_reference_sha256=strict_sha)
            fp=out/(name+'.pt')
            if not fp.exists():
                image=d.pixels(table,r)
                item=dict(**key,**episode(model,proc,image,r,d,a,q))
                d.savept(fp,item)
            z=load(fp)
            assert all(z[k]==v for k,v in key.items())
            assert z['greedy_episodes']==1 and z['prefix_ids'] and z['template']==a.TEMPLATE
            assert z['first_input_ids_sha256']==hashlib.sha256(tensor_bytes(z['prefix_ids'][0])).hexdigest()==a.TOKEN
            assert z['prior'].shape==(3584,) and torch.isfinite(z['prior']).all()
            assert z['quality']==q.classify(proc,z['actions'],z['feedback_consumed'],model.generation_config.eos_token_id)
            stat['strict_direct_eos']+=1
            stat['first_eos']+=int(z['actions'][0] in ([151645],[151643]))
            stat['tool_used']+=int(bool(z['controller_calls']))
            stat['text_nonempty']+=int(bool(proc.decode(z['actions'][-1],skip_special_tokens=True).strip()))
            stat['readable']+=int(z['quality']['category'] in ('readable_answer','readable_plain'))
            files[name]=sha(fp)
            if len(files)%25==0:print(arm,panel,len(files),flush=True)
        assert len(files)==n
        record(out/'complete.json',dict(arm=arm,panel=panel,count=n,images=files,adapter=adapter,lock=lock))
        hashes[panel]=sha(out/'complete.json')
    assert stat['strict_direct_eos']==200 and param_digest(model)==proof['final_digest']
    record(run/'complete.json',dict(arm=arm,adapter=adapter,lock=lock,panels=hashes,images=200,behavior=dict(stat)))


if __name__ == '__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('arm',choices=['rank','protected'])
    cli.add_argument('--model',type=Path)
    cli.add_argument('--proof',type=Path)
    args=cli.parse_args()
    main(args.arm,args.model,args.proof)
