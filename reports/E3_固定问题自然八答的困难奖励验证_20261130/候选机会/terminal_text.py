"""Count the literal final response text of each sampled path from its recorded action."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import torch

def sha(p):
    with p.open("rb") as buf:
        return hashlib.file_digest(buf,"sha256").hexdigest() if hasattr(hashlib,"file_digest") else hashlib.sha256(buf.read()).hexdigest()

def main(root):
    out={}
    for panel in ("98","118"):
        counts=Counter()
        blank_when=Counter()
        term=Counter()
        examples=[]
        source=root/"records"/panel
        proof=json.loads((source/"complete.json").read_bytes())
        for name,digest in sorted(proof["files"].items()):
            path=source/(name+".pt")
            assert digest==sha(path)
            record=torch.load(path,map_location="cpu",weights_only=True)
            assert len(record["actions"])==8 and record["lock"]==proof["lock"]
            image_final=[]
            for turns in record["actions"]:
                last=turns[-1]["text"].strip()
                term[last]+=1
                image_final.append(last)
                called=len(turns)>1
                tagged=bool(re.search(r"<answer>\s*[^\s<].*?</answer>",last,re.I|re.S))
                counts["paths"]+=1
                counts["tool_followups"]+=int(called)
                counts["first_empty"]+=int(not turns[0]["text"].strip())
                counts["last_empty"]+=int(not last)
                counts["last_empty_and_single_eos"]+=int(not last and turns[-1]["ids"]==[151645])
                counts["last_nonempty_answer_tag"]+=int(tagged)
                blank_when[(called,bool(last))]+=1
                if last and len(examples)<10 and last not in examples:
                    examples.append(last)
            counts["images"]+=1
            counts["all_eight_empty_final"]+=int(not any(image_final))
        out[panel]=dict(counts=dict(counts),manifest=sha(source/"complete.json"),unique_final_strings=len(term),
                        common_final_strings=term.most_common(10),nonempty_examples=examples,
                        path_by_last_text={f"tool_{int(c)}_nonempty_{int(n)}":v for (c,n),v in sorted(blank_when.items())})
    print(json.dumps(out,ensure_ascii=False,indent=2))

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    main(p.parse_args().root)
