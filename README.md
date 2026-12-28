# Tabloza PlayWithMe

Reads a MIDI file and tells you which chords to play along with it. Made for karaoke songs: full band, a melody
track, riffs and arpeggios where the chord is never played in one block.

## Used by Tabloza

This library is officially used, with the author's authorisation, by **[Tabloza.live](https://www.tabloza.live/en/)**, the platform for live
entertainment: karaoke, quizzes, bingo and party games run by a host, with guests playing from their phones. In
Tabloza Sing, the karaoke game, it powers PlayWithMe: the chords appear on the lyrics, so a guitarist or keyboard
player can accompany the singer live.

## Usage

```bash
pip install .
python -m tabloza_playwithme song.mid
# {"chords": [{"t": 0.0, "chord": "Am7"}, {"t": 2.18, "chord": "C/E"}, ...]}
```

```python
from tabloza_playwithme import recognize

for chord in recognize("song.mid"):
    print(chord.start, chord.end, chord.name)
```

## How it works

1. For every beat it measures how long each note sounds, ignoring drums and sound effects. Solo lines (the
   voice, a lead) count much less than the accompaniment.
2. It listens to the bass separately: this tells C from Am7, and gives slash chords such as C/E.
3. It picks the most likely sequence of keys and chords for the whole song, with the method of
   [note-seq](https://github.com/magenta/note-seq). When the third is missing, the key decides between major and minor.

Chords: major, minor, augmented, diminished, 7, maj7, m7, m7b5, dim7, 6, m6, sus2, sus4, 9, maj9, m9 and slash chords.

It trusts the beats and bar lines written in the MIDI file. Sus2 and sixth chords are the ones it misses most.

## Results

Share of time in agreement with the annotations (`mir_eval` measures), on 40 songs from
[POP909](https://github.com/music-x-lab/POP909-Dataset) not used for tuning, and on 36 generated karaoke tracks:

| | root | major/minor | sevenths | major/minor with bass |
|---|---|---|---|---|
| POP909 | 80.8% | 77.9% | 56.3% | 75.8% |
| Generated, hard | 92.7% | 92.5% | 87.1% | 91.2% |

POP909 is annotated from the audio while the MIDI files are piano arrangements, so 100% is out of reach there.

```bash
pip install '.[dev]'
pytest
python eval/run.py --pop909 path/to/POP909-Dataset/POP909   # dataset to be downloaded separately
```

## Licence

© 2026 Antonello Migliorelli, [PolyForm Noncommercial 1.0.0](LICENSE): free to use, modify and share for
noncommercial purposes, keeping the author's notice. [Tabloza.live](https://www.tabloza.live/en/) is authorised to use it commercially.
For everyone else, **commercial use needs permission**: ask by opening an
[issue](https://github.com/mccoy88f/tabloza-playwithme/issues).

`tabloza_playwithme/viterbi.py` comes from note-seq by The Magenta Authors and stays under the
[Apache License 2.0](LICENSE-APACHE): see [THIRD_PARTY_NOTICES](THIRD_PARTY_NOTICES.md).
