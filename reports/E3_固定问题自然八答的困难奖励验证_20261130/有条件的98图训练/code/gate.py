"""Validate the registered 216-image result and its scoring/trajectory provenance."""
import hashlib
import json
from pathlib import Path
import sys

STAGE = Path(__file__).resolve().parents[1]
CANDIDATES = STAGE.parents[1] / 'image_only_candidates_20261130'
CANDIDATE_LOCK = '2027fc3e91e9605b9cb4883a51f8f1aa37e70e51a997d9ce83f8d1874000cfa1'
PROTOCOL = 'bfe78278a1931793fde73163b5fa717a25bd11a4f695259b7c9b79e7998996de'

def read(path):
    return json.loads(path.read_bytes())

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    assert sha(STAGE/'事前口径.md') == PROTOCOL
    lock = CANDIDATES/'lock.json'
    assert sha(lock) == CANDIDATE_LOCK
    summary_path = CANDIDATES/'results/summary.json'
    summary = read(summary_path)
    assert summary['lock'] == sha(lock)
    assert all(sha(CANDIDATES/f)==h for f,h in read(lock)['files'].items())
    panels = summary['panels']
    checks = {'de118_lower':panels['118']['differences']['retrieval']['DE_I2T']['ci'][0] > 0,
              'de98':panels['98']['differences']['retrieval']['DE_I2T']['mean'] > 0}
    for tag, panel in panels.items():
        n = int(tag)
        assert panel['images'] == n == 2*panel['pairs'] and panel['slots'] == n*8
        scores = CANDIDATES/'scores'/tag
        records = CANDIDATES/'records'/tag
        score_idx = read(scores/'complete.json')
        assert sha(scores/'complete.json') == panel['scoring']
        assert sha(records/'complete.json') == score_idx['records']
        raw = read(records/'complete.json')
        assert score_idx['lock'] == raw['lock'] == sha(lock)
        assert len(score_idx['files']) == n and score_idx['files'].keys() == raw['files'].keys()
        for image,h in score_idx['files'].items():
            f = scores/(image+'.json')
            assert sha(f) == h and read(f)['source'] == raw['files'][image]
        delta = panel['differences']
        checks[tag+'_mrr'] = delta['retrieval']['MRR']['mean'] >= 0
        checks[tag+'_t2i'] = delta['retrieval']['DE_T2I']['mean'] >= 0
        checks[tag+'_total_de'] = delta['total']['DE_I2T']['mean'] >= 0
    assert set(panels) == {'98','118'} and len(checks) == 8
    assert checks == summary['checks'] and all(checks.values()) == summary['advance']
    receipt = {'candidate_summary':sha(summary_path),'candidate_lock':sha(lock),'protocol':PROTOCOL,
               'checks':checks,'advance':summary['advance']}
    output = STAGE/'gate_receipt.json'
    if output.exists():
        assert read(output) == receipt
    else:
        temp = output.with_suffix('.part')
        temp.write_text(json.dumps(receipt, ensure_ascii=False, indent=2)+'\n')
        temp.replace(output)
    print('advance' if receipt['advance'] else 'skip')

if __name__ == '__main__':
    main()
