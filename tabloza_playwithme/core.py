# Copyright (c) 2026 Antonello Migliorelli. PolyForm Noncommercial License 1.0.0: see LICENSE.
"""Accordi di un file MIDI: note e basso di ogni movimento, poi la sequenza più probabile."""
from dataclasses import dataclass

import numpy as np
import pretty_midi

from .viterbi import key_chord_distribution, key_chord_viterbi

SHARPS = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]

# Suffisso -> note dell'accordo (semitoni dalla fondamentale).
KINDS = {
    "": (0, 4, 7), "m": (0, 3, 7), "aug": (0, 4, 8), "dim": (0, 3, 6),
    "7": (0, 4, 7, 10), "maj7": (0, 4, 7, 11), "m7": (0, 3, 7, 10), "m7b5": (0, 3, 6, 10),
    "dim7": (0, 3, 6, 9), "6": (0, 4, 7, 9), "m6": (0, 3, 7, 9),
    "sus2": (0, 2, 7), "sus4": (0, 5, 7),
    "9": (0, 4, 7, 10, 2), "maj9": (0, 4, 7, 11, 2), "m9": (0, 3, 7, 10, 2),
}
TRIADS = ("", "m")
SEVENTHS = ("7", "maj7", "m7", "m7b5")
SUSPENDED = ("sus2", "sus4")
CHORDS = [(None, "N")] + [(root, kind) for root in range(12) for kind in KINDS]

# Programmi General MIDI senza un'altezza utile: effetti di sintesi, percussioni, rumori.
UNPITCHED = set(range(96, 104)) | set(range(112, 128))


@dataclass(frozen=True)
class Settings:
    concentration: float = 35.0     # quanto le note devono somigliare all'accordo
    melody: float = 0.15             # peso di voce e strumenti solisti rispetto all'accompagnamento
    compression: float = 0.3        # <1: le note molto ripetute pesano meno
    bass_root: float = 9.5          # premio se il basso suona la fondamentale
    bass_tone: float = 3.6          # premio se il basso suona un'altra nota dell'accordo
    seventh_cost: float = 0.85       # gli accordi meno comuni devono «meritarselo»
    sus_cost: float = 4.9
    rare_cost: float = 2.7
    change_downbeat: float = 0.45    # probabilità di cambio accordo sul primo movimento
    change_beat: float = 0.26        # e sugli altri
    key_change: float = 0.001
    out_of_key: float = 0.005
    slash_share: float = 0.66        # quota di tempo del basso per scrivere un rivolto


DEFAULT = Settings()


@dataclass(frozen=True)
class Chord:
    start: float
    end: float
    root: int
    kind: str
    bass: int

    @property
    def name(self):
        slash = "" if self.bass == self.root else "/" + SHARPS[self.bass]
        return SHARPS[self.root] + self.kind + slash


@dataclass(frozen=True)
class Frames:
    """Un movimento per riga: confini, primo movimento o no, energia per nota (accompagnamento e melodia), basso."""
    bounds: np.ndarray
    downbeat: np.ndarray
    pitches: np.ndarray
    melody: np.ndarray
    bass: np.ndarray


def _is_melody(instrument):
    """Una nota alla volta, dal Do centrale in su: canta, non accompagna."""
    notes = sorted(instrument.notes, key=lambda note: note.start)
    together = sum(b.start < a.end - 0.05 and b.start - a.start < 0.05 for a, b in zip(notes, notes[1:]))
    return np.median([note.pitch for note in notes]) >= 60 and together <= 0.05 * len(notes)


def read_frames(path):
    midi = path if isinstance(path, pretty_midi.PrettyMIDI) else pretty_midi.PrettyMIDI(str(path))
    parts = [i for i in midi.instruments if i.notes and not i.is_drum and i.program not in UNPITCHED]
    notes = [(note, _is_melody(part)) for part in parts for note in part.notes if note.end > note.start]
    if not notes:
        return None
    end = max(note.end for note, _ in notes)
    beats = midi.get_beats()
    bounds = np.append(beats[beats < end - 1e-6], end)
    downbeats = midi.get_downbeats()
    downbeat = np.array([np.abs(downbeats - t).min() < 1e-3 for t in bounds[:-1]])
    count = len(bounds) - 1
    pitches = np.zeros((2, count, 12))
    # Il basso è la nota più grave in ogni quarto di movimento.
    slots = 4
    lowest = np.full((count, slots), 128)
    for note, melody in notes:
        first = max(0, np.searchsorted(bounds, note.start, side="right") - 1)
        for i in range(first, count):
            if bounds[i] >= note.end:
                break
            length = bounds[i + 1] - bounds[i]
            a = max(0.0, (note.start - bounds[i]) / length)
            b = min(1.0, (note.end - bounds[i]) / length)
            pitches[int(melody), i, note.pitch % 12] += (b - a) * note.velocity / 100
            centers = (np.arange(slots) + 0.5) / slots
            inside = (centers >= a) & (centers < b)
            lowest[i, inside] = np.minimum(lowest[i, inside], note.pitch)
    bass = np.zeros((count, 12))
    for i, s in zip(*np.nonzero(lowest < 60)):
        bass[i, lowest[i, s] % 12] += 1 / slots
    return Frames(bounds, downbeat, pitches[0], pitches[1], bass)


def _templates():
    notes = np.zeros((len(CHORDS), 12))
    roots = np.zeros((len(CHORDS), 12))
    for i, (root, kind) in enumerate(CHORDS[1:], 1):
        notes[i, [(root + offset) % 12 for offset in KINDS[kind]]] = 1
        roots[i, root] = 1
    return notes, roots


_NOTES, _ROOTS = _templates()
_UNIT = _NOTES / np.maximum(1, np.linalg.norm(_NOTES, axis=1))[:, None]


def _frame_loglik(frames, s):
    energy = (frames.pitches + s.melody * frames.melody) ** s.compression
    norm = np.linalg.norm(energy, axis=1)
    energy[norm > 0] /= norm[norm > 0, None]
    loglik = s.concentration * energy @ _UNIT.T
    loglik += frames.bass @ (s.bass_root * _ROOTS + s.bass_tone * (_NOTES - _ROOTS)).T
    loglik -= [0 if kind in TRIADS or root is None else s.seventh_cost if kind in SEVENTHS
               else s.sus_cost if kind in SUSPENDED else s.rare_cost for root, kind in CHORDS]
    # «Nessun accordo» solo dove non suona quasi niente.
    loglik[:, 0] = np.where(norm > 0, 0.4 * s.concentration, s.concentration)
    return loglik


def decode(frames, settings=DEFAULT):
    if frames is None or len(frames.bounds) < 2:
        return []
    s = settings
    prior = key_chord_distribution([set(np.flatnonzero(row)) for row in _NOTES], s.out_of_key)
    change = np.where(frames.downbeat, s.change_downbeat, s.change_beat)
    path = [chord for _, chord in key_chord_viterbi(_frame_loglik(frames, s), prior, change, s.key_change)]
    chords, first = [], 0
    for i in range(1, len(path) + 1):
        if i < len(path) and path[i] == path[first]:
            continue
        root, kind = CHORDS[path[first]]
        if root is not None:
            share = frames.bass[first:i].sum(axis=0)
            bass = int(share.argmax())
            is_slash = bass != root and _NOTES[path[first], bass] and share[bass] >= s.slash_share * (i - first)
            chords.append(Chord(float(frames.bounds[first]), float(frames.bounds[i]), root, kind,
                                bass if is_slash else root))
        first = i
    return chords


def recognize(path, settings=DEFAULT):
    """Accordi del file MIDI, in ordine di tempo."""
    return decode(read_frames(path), settings)
