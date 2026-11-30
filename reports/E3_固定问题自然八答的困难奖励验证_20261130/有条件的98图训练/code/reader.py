"""Start the unchanged CPU scorer with the 98-image training bank."""
from pathlib import Path
import sys

stage=Path(__file__).resolve().parents[1]
base=stage.parents[1]
sys.path.insert(0,str(base/'aftertool_joint_pool_20261127/scoring/code'))
import pool_reader

pool_reader.SCORING=base/'joint_answer_pairs_20261127/fresh98'
pool_reader.service()
