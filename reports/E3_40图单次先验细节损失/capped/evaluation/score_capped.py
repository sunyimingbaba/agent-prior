"""Use the same two matching controls on the previously fixed train-side galleries."""
import argparse
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT.parent/'evaluation'))
import score_margin as scoring


def run(batch):
    scoring.ROOT=ROOT
    scoring.HERE=HERE
    scoring.score(batch,'holdout')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('batch',choices=list('abc'))
    run(p.parse_args().batch)
