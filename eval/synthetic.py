# Copyright (c) 2026 Antonello Migliorelli. PolyForm Noncommercial License 1.0.0: see LICENSE.
"""Basi da karaoke inventate, con accordi noti: basso, chitarra, archi, melodia, batteria."""
import random

import pretty_midi

from metrics import QUALITY, ROOTS
from tabloza_playwithme.core import KINDS

# Giri come (gradi dalla tonica, tipo, basso in semitoni dalla fondamentale).
PROGRESSIONS = [
    [(0, "", 0), (7, "", 0), (9, "m", 0), (5, "", 0)],
    [(9, "m7", 0), (2, "m7", 0), (7, "7", 0), (0, "maj7", 0)],
    [(0, "", 0), (7, "", 4), (9, "m", 0), (5, "", 0), (0, "", 7), (7, "sus4", 0), (7, "", 0), (0, "", 0)],
    [(0, "sus2", 0), (5, "maj7", 0), (2, "m9", 0), (7, "9", 0)],
    [(9, "m", 0), (4, "", 8 - 4), (5, "", 0), (2, "m", 3), (4, "7", 0), (9, "m", 0)],
    [(0, "", 0), (4, "m7b5", 0), (9, "7", 0), (2, "m", 0), (5, "m", 0), (0, "", 7), (7, "7", 0), (0, "6", 0)],
]


def make(seed, hard=True):
    """Restituisce (PrettyMIDI, [(inizio, fine, etichetta)])."""
    r = random.Random(seed)
    beat = 60 / r.choice([72, 92, 110, 126])
    midi = pretty_midi.PrettyMIDI(initial_tempo=60 / beat)
    bass, guitar, pad, melody = (pretty_midi.Instrument(p) for p in (33, 25, 48, 73))
    drums = pretty_midi.Instrument(0, is_drum=True)
    key = r.randrange(12)
    pad_on = not hard or r.random() < 0.5
    walking = hard and r.random() < 0.5
    foreign = 0.35 if hard else 0.12
    reference, t = [], 0.0

    def play(instrument, pitch, start, length, velocity):
        shift = r.uniform(-0.02, 0.02) * beat if hard and start > 0.1 else 0
        instrument.notes.append(pretty_midi.Note(velocity, pitch, start + shift, start + shift + length * 0.95))

    for _ in range(3):
        for degree, kind, low in PROGRESSIONS[seed % len(PROGRESSIONS)]:
            beats = r.choice([2, 4]) if hard else 4
            root = (key + degree) % 12
            tones = [root + n for n in KINDS[kind]]
            low_pitch = 36 + (root + low) % 12
            fifth = low_pitch + (7 if low == 0 and 7 in KINDS[kind] else 0)
            for k in range(beats):
                pitch = low_pitch if k % 2 == 0 else fifth
                if walking and k == beats - 1 and beats == 4:
                    pitch = low_pitch + r.choice([-2, -1, 1, 2])
                play(bass, pitch, t + k * beat, beat, 95)
            order = r.sample(range(len(tones)), len(tones)) if hard else range(len(tones))
            order = list(order)
            for k in range(beats * 2):
                play(guitar, 48 + tones[order[k % len(order)]], t + k * beat / 2, beat / 2, 75)
            if pad_on:
                for tone in tones:
                    play(pad, 60 + tone % 12, t, beats * beat, 55)
            for k in range(beats):
                note = key + r.choice([0, 2, 4, 5, 7, 9, 11]) if r.random() < foreign else r.choice(tones)
                play(melody, 72 + note % 12, t + k * beat, beat, 90)
                play(drums, 38 if k % 2 else 36, t + k * beat, 0.1, 100)
            text = ROOTS[root] + ":" + QUALITY[kind]
            if low:
                text += "/" + {3: "b3", 4: "3", 7: "5"}[low]
            reference.append((t, t + beats * beat, text))
            t += beats * beat
    # Senza un tempo in 4/4 esplicito i primi movimenti non sarebbero segnati.
    midi.time_signature_changes.append(pretty_midi.TimeSignature(4, 4, 0))
    midi.instruments += [bass, guitar, pad, melody, drums]
    return midi, reference
