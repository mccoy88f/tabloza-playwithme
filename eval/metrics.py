# Copyright (c) 2026 Antonello Migliorelli. PolyForm Noncommercial License 1.0.0: see LICENSE.
"""Confronto con accordi annotati, con le misure di mir_eval."""
import mir_eval
import numpy as np

QUALITY = {"": "maj", "m": "min", "aug": "aug", "dim": "dim", "7": "7", "maj7": "maj7", "m7": "min7",
           "m7b5": "hdim7", "dim7": "dim7", "6": "maj6", "m6": "min6", "sus2": "sus2", "sus4": "sus4",
           "9": "9", "maj9": "maj9", "m9": "min9"}
ROOTS = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
DEGREE = {2: "2", 3: "b3", 4: "3", 5: "4", 6: "b5", 7: "5", 8: "#5", 9: "6", 10: "b7", 11: "7"}
MEASURES = ("root", "majmin", "sevenths", "mirex", "majmin_inv", "tetrads", "tetrads_inv")


def label(chord):
    text = ROOTS[chord.root] + ":" + QUALITY[chord.kind]
    return text if chord.bass == chord.root else text + "/" + DEGREE[(chord.bass - chord.root) % 12]


def segments(chords):
    """Lista (inizio, fine, etichetta) senza buchi."""
    out, t = [], 0.0
    for c in chords:
        if c.start > t + 1e-6:
            out.append((t, c.start, "N"))
        out.append((c.start, c.end, label(c)))
        t = c.end
    return out or [(0.0, 1.0, "N")]


def score(reference, estimate):
    def split(rows):
        return np.array([r[:2] for r in rows], dtype=float), [r[2] for r in rows]
    ref_i, ref_l = split(reference)
    est_i, est_l = split(estimate)
    est_i, est_l = mir_eval.util.adjust_intervals(est_i, est_l, ref_i.min(), ref_i.max(), "N", "N")
    spans, a, b = mir_eval.util.merge_labeled_intervals(ref_i, ref_l, est_i, est_l)
    weight = mir_eval.util.intervals_to_durations(spans)
    out = {m: mir_eval.chord.weighted_accuracy(getattr(mir_eval.chord, m)(a, b), weight) for m in MEASURES}
    out["changes"] = len(estimate) / max(1, len(reference))
    return out
