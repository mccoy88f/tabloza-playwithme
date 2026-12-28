# Copyright (c) 2026 Antonello Migliorelli. PolyForm Noncommercial License 1.0.0: see LICENSE.
import numpy as np
import pretty_midi
import pytest

import metrics
import synthetic
from tabloza_playwithme import recognize
from tabloza_playwithme.viterbi import key_chord_distribution, key_chord_viterbi


def song(*bars, melody=()):
    """Una battuta di 2 secondi per accordo: basso (prima nota) e accompagnamento tenuti."""
    midi = pretty_midi.PrettyMIDI(initial_tempo=120)
    midi.time_signature_changes.append(pretty_midi.TimeSignature(4, 4, 0))
    bass, piano, voice = (pretty_midi.Instrument(p) for p in (33, 0, 73))
    for i, (low, *notes) in enumerate(bars):
        bass.notes.append(pretty_midi.Note(90, low, 2 * i, 2 * i + 2))
        piano.notes += [pretty_midi.Note(80, n, 2 * i, 2 * i + 2) for n in notes]
    voice.notes += [pretty_midi.Note(100, n, i / 2, i / 2 + 0.5) for i, n in enumerate(melody)]
    midi.instruments += [i for i in (bass, piano, voice) if i.notes]
    return midi


def names(midi):
    return [chord.name for chord in recognize(midi)]


@pytest.mark.parametrize("bars, expected", [
    ([(36, 60, 64, 67), (33, 57, 60, 64), (41, 60, 65, 69), (43, 59, 62, 67)], ["C", "Am", "F", "G"]),
    ([(36, 60, 64, 67), (40, 60, 64, 67), (41, 60, 65, 69)], ["C", "F"]),
    ([(38, 60, 65, 69), (43, 59, 62, 65), (36, 59, 64, 67)], ["Dm7", "G7", "Cmaj7"]),
    ([(43, 60, 62, 67), (43, 59, 62, 67)], ["Gsus4", "G"]),
])
def test_chords(bars, expected):
    assert [n for n in names(song(*bars))] == expected


def test_slash_chord():
    assert names(song((41, 60, 65, 69), (40, 60, 64, 67), (38, 57, 62, 65))) == ["F", "C/E", "Dm"]


def test_missing_third_follows_the_key():
    # Do senza terza in mezzo a Sol minore e Mi bemolle: è minore, non maggiore.
    assert names(song((43, 58, 62, 67), (36, 60, 67), (39, 58, 63, 67)))[1] == "Cm"


def test_melody_does_not_change_the_chord():
    chord = (36, 60, 64, 67)
    assert names(song(chord, chord, melody=[72, 74, 76, 77, 79, 77, 76, 74])) == ["C"]


def test_drums_only_and_empty_files():
    midi = pretty_midi.PrettyMIDI()
    assert recognize(midi) == []
    drums = pretty_midi.Instrument(0, is_drum=True)
    drums.notes.append(pretty_midi.Note(100, 36, 0, 1))
    midi.instruments.append(drums)
    assert recognize(midi) == []


def test_viterbi_matches_brute_force():
    chords = [set(), {0, 4, 7}, {7, 11, 2}]
    prior = key_chord_distribution(chords, 0.05)
    loglik = np.random.default_rng(3).normal(size=(4, 3)) * 3
    change, key_change = np.array([0.5, 0.4, 0.2, 0.4]), 0.01
    states = [(k, c) for k in range(12) for c in range(3)]
    best = {s: np.log(prior[s] / 12) + loglik[0, s[1]] for s in states}
    for f in range(1, 4):
        def step(a, b):
            if a[0] != b[0]:
                return np.log(key_change / 11 * prior[b])
            moved = np.log((1 - key_change) * change[f] * prior[b])
            return max(moved, np.log((1 - key_change) * (1 - change[f]))) if a == b else moved
        best = {b: max(best[a] + step(a, b) for a in states) + loglik[f, b[1]] for b in states}
    path = key_chord_viterbi(loglik, prior, change, key_change)
    assert path[-1] == max(best, key=best.get)


def test_accuracy_does_not_drop():
    rows = [metrics.score(ref, metrics.segments(recognize(midi)))
            for midi, ref in (synthetic.make(seed) for seed in range(100, 112))]
    mean = {name: np.mean([row[name] for row in rows]) for name in metrics.MEASURES}
    assert mean["majmin"] > 0.88
    assert mean["tetrads_inv"] > 0.75
