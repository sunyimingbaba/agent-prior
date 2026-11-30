"""Validate the exact emitted token and corresponding hidden state from greedy training traces."""
import hashlib
import json
from pathlib import Path

import torch


def read(path):
    return json.loads(path.read_bytes())


def main():
    base=Path(__file__).resolve().parents[1]
    config=Path('/private/AGSE_E1_20261110/legacy/assets/models/Qwen2.5-VL-7B-Instruct/generation_config.json')
    terminal=set(read(config)['eos_token_id'])
    output={}
    for batch in ('a','b','c'):
        folder=base/'batches'/batch/'models/margin'
        counts={'only_terminal_token':0,'terminators':{},'zero_hidden_error':0,'records':0,'tool_calls':0}
        for step in read(folder/'steps.json'):
            f=folder/'trajectories'/(step['image']+'.greedy.pt')
            assert hashlib.sha256(f.read_bytes()).hexdigest()==step['greedy']
            trace=torch.load(f,map_location='cpu',weights_only=True)
            actions=trace['actions']
            assert len(actions)==len(trace['prefix_ids']) and trace['image']==step['image']
            assert torch.equal(trace['tokens_before_terminal'],torch.tensor([trace['prefix_ids'][-1][0]+actions[-1][:-1]]))
            counts['records']+=1
            counts['tool_calls']+=len(trace['calls'])
            if sum(map(len,actions))==1 and actions[0][0] in terminal:
                counts['only_terminal_token']+=1
                t=actions[0][0]
                counts['terminators'][t]=1+counts['terminators'].get(t,0)
            counts['zero_hidden_error']+=int(torch.equal(trace['hidden'],trace['replay']))
        assert counts['records']==40
        output[batch]=counts
    dest=base/'training_audit/actions.json'
    dest.write_text(json.dumps(output,indent=2)+'\n')


if __name__=='__main__':
    main()
