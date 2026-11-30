"""Export the frozen native caption bank in the original pool_reader row order."""
import argparse
import hashlib
from pathlib import Path

import numpy as np
import torch


def prepare(source, output):
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    if digest != "5c0dcbba85f01c5a60ee68d0bbcd61911e49d2d575c3645e6b9c432eedc2af63":
        raise ValueError(f"Unexpected native caption bank {digest}")
    bank = torch.load(source, map_location="cpu", weights_only=True)
    tokens = bank["tokens"].numpy()
    features = bank["features"].numpy()
    even = np.array([
        int(hashlib.sha256(",".join(map(str, row)).encode()).hexdigest()[-1], 16) % 2 == 0
        for row in tokens.tolist()
    ])
    assert len(even) == 1635 and even.sum() == 798
    assert features.shape == (len(even), 768)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("wb") as f:
        np.savez(f, features=features, tokens=tokens, even=even)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    prepare(args.source, args.output)
