# Copyright (c) 2026 Antonello Migliorelli. PolyForm Noncommercial License 1.0.0: see LICENSE.
"""Misura la precisione su basi generate e, se indicato, su POP909."""
import argparse
import random
import sys
import warnings
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import metrics  # noqa: E402
import synthetic  # noqa: E402
from tabloza_playwithme import recognize  # noqa: E402


def pop909(folder, count):
    """Stessi brani a ogni esecuzione (seme fisso): non vanno usati per la messa a punto."""
    ids = sorted(p.name for p in Path(folder).iterdir() if p.name.isdigit())
    for i in random.Random(7).sample(ids, count):
        lines = (Path(folder) / i / "chord_audio.txt").read_text().splitlines()
        reference = [(float(a), float(b), c) for a, b, c in (line.split() for line in lines)]
        yield str(Path(folder) / i / f"{i}.mid"), reference


def report(title, songs):
    rows = [metrics.score(reference, metrics.segments(recognize(midi))) for midi, reference in songs]
    print(f"{title} ({len(rows)})")
    for name in metrics.MEASURES:
        print(f"  {name:12} {100 * np.nanmean([row[name] for row in rows]):.1f}%")


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    parser = argparse.ArgumentParser()
    parser.add_argument("--pop909", help="cartella POP909 del dataset")
    parser.add_argument("--songs", type=int, default=40)
    args = parser.parse_args()
    report("Basi semplici", (synthetic.make(seed, hard=False) for seed in range(18)))
    report("Basi difficili", (synthetic.make(seed) for seed in range(36)))
    if args.pop909:
        report("POP909", pop909(args.pop909, args.songs))
