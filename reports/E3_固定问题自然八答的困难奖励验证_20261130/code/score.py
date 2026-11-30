"""Project archived terminal states once using the original frozen four-thread reader."""
from pathlib import Path
import sys
import time
import numpy as np
import torch
from layout import BASE, ROOT, SOURCES, QUERY, locked, read, save, sha

sys.path.insert(0, str(BASE/'aftertool_joint_pool_20261127/scoring/code'))
import pool_reader


@torch.inference_mode()
def main():
    lock = locked()
    assert sha(Path(pool_reader.__file__)) == lock['reader']
    sig = sha(ROOT/'lock.json')
    for tag, folder in SOURCES.items():
        pool_reader.SCORING = folder
        reader = pool_reader.Reader()
        assert torch.get_num_threads() == 4
        files = {}
        for name, row in reader.rows.items():
            src = ROOT/'records'/tag/(name+'.pt')
            out = ROOT/'scores'/tag/(name+'.json')
            while not src.is_file():
                time.sleep(3)
            record = torch.load(src, map_location='cpu', weights_only=True)
            assert record['query'] == QUERY and record['lock'] == sig and record['rgb'] == row['rgb_sha256']
            src_sha = sha(src)
            if not out.exists():
                states = record['terminal_hidden']
                original = reader.native.img_embeds
                features = {}
                def capture(*args, **kwargs):
                    result = original(*args, **kwargs)
                    key = kwargs['agent_hidden'].float().contiguous().numpy().tobytes()
                    features[key] = result['image_feats'][0].double()
                    return result
                reader.native.img_embeds = capture
                try:
                    measures = reader.score(name,states)
                finally:
                    reader.native.img_embeds = original
                texts = reader.hard[name].double()
                scores = torch.stack([texts @ features[s.float().contiguous().numpy().tobytes()] for s in states])
                signed = scores[:,::2] - scores[:,1::2]
                archived = [x['hard_margins'] + x['DE'] + x['FG'] for x in measures['items']]
                np.testing.assert_array_equal(signed.numpy(),np.asarray(archived))
                actions = record['actions']
                save(out,dict(image=name, rgb=row['rgb_sha256'], lock=sig, source=src_sha, pair=row['pair'],side=row['side'],
                              r2=measures['r2'], format=record['format'], text_scores=scores.tolist(),
                              rr=[x['other_caption_rr'] for x in measures['items']], tool_paths=sum(len(t)>1 for t in actions),
                              empty_first=sum(not t[0]['text'].strip() for t in actions)))
            saved = read(out)
            assert saved['lock'] == sig and saved['source'] == src_sha
            files[name] = sha(out)
            print(tag,len(files),name,flush=True)
        complete = ROOT/'records'/tag/'complete.json'
        while not complete.exists():
            time.sleep(2)
        raw = read(complete)['files']
        assert set(raw) == set(files) and all(read(ROOT/'scores'/tag/(n+'.json'))['source']==h for n,h in raw.items())
        save(ROOT/'scores'/tag/'complete.json',dict(files=files,records=sha(complete),lock=sig))
        del reader

if __name__ == '__main__':
    main()
