"""Bind both restored adapters to the matched first optimizer step and the archive indices."""
from pathlib import Path
import hashlib,json
import torch


def read(p):
    return json.loads(p.read_bytes())


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main(root):
    b=root/'batches/a'
    paths={arm:b/'models'/arm for arm in ('rank','pair')}
    by_arm={};first={}
    for arm,p in paths.items():
        done=read(p/'complete.json');log=read(p/'steps.json')
        audit=read(b/(arm+'_audit.json'));opt=read(b/(arm+'_optimizer_audit.json'))
        assert done['scores']==sha(p/'steps.json')==opt['step_history_sha256']
        assert done['lock']==sha(root/'training_lock.json') and done['final']==audit['final']==opt['model_sha256']
        assert done['updates']==opt['weight_changes']==audit['optimizer_steps']
        assert all(s['coefficient']==read(root/'calibration.json')['coefficient'] for s in log)
        assert all(row['before_weights']==s['before_weights'] for s in log for row in s['members'])
        sigs=[(m['rng'],m['image']) for s in log for m in s['members']]
        assert len(set(sigs))==40 and sorted(r for r,_ in sigs)==[231000000+1000*i for i in range(40)]
        s=log[0]
        first[arm]=(s,[(p/'trajectories'/(m['image']+'.greedy.pt')) for m in s['members']])
        by_arm[arm]=dict(complete_hash=sha(p/'complete.json'),adapter_sha256=done['final'],
                          steps_sha256=done['scores'],optimizer_and_trajectories_index=sha(b/(arm+'_audit.json')),
                          optimizer_verification=sha(b/(arm+'_optimizer_audit.json')),indexed_files=len(audit['archive']),
                          updates=done['updates'],unique_images=len(set(sigs)),identical_lora_tensors=opt['identical_exported_lora_tensors'],
                          adamw_steps=opt['adamw_step_histogram'],nonzero_aux=sum(s['aux_norm']>0 for s in log),
                          exact_hidden_replay=sum(s['exact_hidden_replay'] for s in audit['groups']),
                          one_token_eos=sum(s['first_token_eos'] for s in audit['groups']),tool_calls=sum(s['tool_calls'] for s in audit['groups']),
                          maximum_direction_error=max(s['max_direction_error'] for s in audit['groups']))
    r,rf=first['rank'];p,pf=first['pair']
    for key in ('before_weights','rf_gradient_sha256','rf_norm','coefficient'):
        assert r[key]==p[key]
    for left,right,lf,rt in zip(r['members'],p['members'],rf,pf):
        for k in ('image','rng','index','side','projection','trajectory','reward','advantage'):
            assert left[k]==right[k]
        l=torch.load(lf,map_location='cpu',weights_only=True);q=torch.load(rt,map_location='cpu',weights_only=True)
        for k in ('actions','calls','prefix_ids'):
            assert l[k]==q[k]
        for k in ('hidden','replay','tokens_before_terminal','visual'):
            assert torch.equal(l[k],q[k])
    index=dict(arms=by_arm,first_pair=r['pair'],same_first_pair_trajectories_reward_and_actual_greedy=True,
               first_before_weights=r['before_weights'],first_rfpo_gradient_sha256=r['rf_gradient_sha256'],
               training_lock=sha(root/'training_lock.json'),calibration=sha(root/'calibration.json'),
               verification_sources={f.name:sha(f) for f in sorted((root/'training_audit').glob('*.py'))})
    (root/'training_audit/training_index.json').write_text(json.dumps(index,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    main(Path(__file__).resolve().parents[1])
