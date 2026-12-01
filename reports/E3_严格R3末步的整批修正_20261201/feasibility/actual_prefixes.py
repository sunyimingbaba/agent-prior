"""Audit the actual first-turn and post-feedback input token IDs without model inference."""
from collections import Counter
from pathlib import Path
import hashlib
import json
import torch
from tokenizers import Tokenizer
import natural_routes as n


def main():
    assets = Path('/private/AGSE_E1_20261110/legacy/assets/models/Qwen2.5-VL-7B-Instruct')
    tokenizer = Tokenizer.from_file(str(assets / 'tokenizer.json'))
    eos = n.read(assets / 'generation_config.json')['eos_token_id']
    encode = lambda s: tokenizer.encode(s, add_special_tokens=False).ids
    asst = encode('<|im_start|>assistant\n')
    assert len(asst) == 3
    roster = {x['image'] for x in n.read(n.GAL / 'roster.json')['rows']}
    counters = {'all216':Counter(), 'train40':Counter()}
    templates=set()
    examples=[]
    for panel in ('98','118'):
        manifest=n.read(n.SOURCE / 'records' / panel / 'complete.json')
        for name,sha in manifest['files'].items():
            source=n.SOURCE/'records'/panel/(name+'.pt')
            assert n.sha(source)==sha
            raw=torch.load(source,map_location='cpu',weights_only=True)
            ctx = [t.flatten().tolist() for t in raw['context_ids']]
            assert ctx[0][-len(asst):] == asst
            text0=tokenizer.decode(ctx[0],skip_special_tokens=False)
            # The frozen few-shot demonstration presents the real feedback in a user chat turn.
            assert '<|im_start|>user\n<result>harbor ' in text0
            assert '</result><|im_end|>\n<|im_start|>assistant\n<answer>' in text0
            templates.add(raw['template'])
            c=Counter(images=1,first_input_ends_in_assistant=1)
            checked_contexts=set()
            for path in raw['actions']:
                first=path[0]
                assert first['context']==0
                c['first_actions']+=1
                c['first_action_direct_eos']+=int(first['ids']==[151645])
                for prev,a in zip(path,path[1:]):
                    k,j=prev['context'],a['context']
                    inline=prev['text']+'\n<result>'+raw['feedback']+'</result>\n'
                    added=ctx[j][len(ctx[k]):]
                    assert ctx[j]==ctx[k]+encode(inline)
                    assert added[-len(asst):]!=asst
                    c['post_feedback_actions']+=1
                    c['prior_round_final_configured_eos']+=int(prev['ids'][-1] in eos)
                    c['post_action_starts_im_start']+=int(a['ids'][0]==asst[0])
                    c['post_action_immediate_eos']+=int(a['ids']==[151645])
                    c['post_action_contains_addCriterion']+=int('addCriterion' in tokenizer.decode(a['ids'],skip_special_tokens=False))
                    checked_contexts.add(j)
                    if name=='1455.tif' and not examples:
                        examples.append(dict(image=name,first_tail=text0[-115:],appended=tokenizer.decode(added,skip_special_tokens=False),
                                             appended_ids=added,actual_previous_ids=prev['ids']))
            assert checked_contexts==set(range(1,len(ctx)))
            c['post_feedback_distinct_inputs']=len(checked_contexts)
            c['post_inputs_match_inline_without_new_assistant']=len(checked_contexts)
            c['images_with_post_input']=int(bool(checked_contexts))
            counters['all216'].update(c)
            if name in roster:counters['train40'].update(c)
    assert counters['all216']['images']==216 and counters['train40']['images']==40 and len(templates)==1
    template_hash=hashlib.sha256(next(iter(templates)).encode()).hexdigest()
    assert template_hash==n.read(n.SOURCE/'lock.json')['template']
    res=dict(configured_eos=eos,assistant_generation_prompt=asst,counters=counters,
             first_prompt_sha=template_hash,examples=examples,
             generation_config_sha=n.sha(assets/'generation_config.json'),
             tokenizer_sha=n.sha(assets/'tokenizer.json'),sampler=n.read(n.SOURCE/'lock.json')['sampler'])
    (n.HERE/'actual_prefixes.json').write_text(json.dumps(res,indent=2,allow_nan=False)+'\n')
    print(counters)

if __name__=='__main__':main()
