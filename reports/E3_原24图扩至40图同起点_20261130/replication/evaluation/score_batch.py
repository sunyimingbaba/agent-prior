"""Apply the unchanged first batch scorers to one independent training sample."""
import argparse
from pathlib import Path
import sys

REPLICATION=Path(__file__).resolve().parents[1]
EXPERIMENT=REPLICATION.parent
sys.path.insert(0,str(EXPERIMENT/'evaluation'))
import score_holdout
import score_formal


def run(batch, mode):
    root=REPLICATION/batch
    sha=score_holdout.sha
    read=score_holdout.read
    for name in ('manifest.json','roster.json','rows.json'):
        assert sha(root/'inputs'/name)==sha(EXPERIMENT/'inputs'/name)
    lock=read(root/'training_lock.json')
    assert lock['seed_base']=={'b':231100000,'c':231200000}[batch]
    common=read(EXPERIMENT/'training_lock.json')
    for k in ('adapter','query','template','optimizer','lr'):
        assert common[k]==lock[k]
    for mod in (score_holdout,score_formal):
        mod.ROOT=root
        mod.HERE=root/'evaluation'
    score_holdout.HERE.mkdir(exist_ok=True)
    if mode=='formal':score_formal.main()
    else:score_holdout.compute()


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('batch',choices=['b','c'])
    p.add_argument('mode',choices=['formal','holdout'])
    args=p.parse_args()
    run(args.batch,args.mode)
