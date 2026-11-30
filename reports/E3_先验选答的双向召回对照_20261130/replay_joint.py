"""Apply the frozen third-panel rule to the two earlier, already studied panels."""
from pathlib import Path
import argparse
import sys

import numpy as np

from select_and_evaluate import HERE, ROWS, heldout, load_panel, save
sys.path.insert(0, str(HERE / "independent"))
from select_jointly import choose


def main():
    parser = argparse.ArgumentParser()
    for key in ("features", "scores", "output"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with np.load(args.features / "bank.npz") as bank:
        even = bank["even"]
        panels = {k: load_panel(k, args.features, args.scores, bank["features"]) for k in ROWS}
    ids = np.concatenate([p["ids"] for p in panels.values()])
    hidden = np.zeros_like(even)
    hidden[ids] = True
    hidden[even] = False
    hidden[ids[:, 0]] = False
    choices, visible = {}, {}
    for k, p in panels.items():
        choices[k], visible[k] = choose(p, even, hidden)
    save(args.output / "selection.json", choices)
    out = {k: dict(**heldout(p, choices[k], hidden), visible=visible[k]) for k, p in panels.items()}
    save(args.output / "summary.json", out)


if __name__ == "__main__":
    main()
