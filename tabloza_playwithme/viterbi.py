# Copyright 2024 The Magenta Authors.
# Modifications copyright 2026 Antonello Migliorelli.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# This file was changed from note_seq/chord_inference.py (github.com/magenta/note-seq,
# commit 35825508885343fb06f93dc87ff491dbbf034505):
#  - chord kinds are a parameter instead of a constant;
#  - the dependencies on NoteSequence, protobuf and absl are gone;
#  - the chord change probability can differ from frame to frame;
#  - transitions are computed by block instead of with the full matrix (the small
#    redistribution term for the previous chord is dropped);
#  - reading notes and scoring frames moved to core.py, with a different method.
"""Most likely sequence of (key, chord) pairs, from the likelihood of each frame."""
import numpy as np

# Pitch classes in a key (rooted at zero).
_KEY_PITCHES = [0, 2, 4, 5, 7, 9, 11]


def key_chord_distribution(chords, chord_pitch_out_of_key_prob):
  """Probability distribution over chords for each key.

  Args:
    chords: List of sets of pitch classes; an empty set is "no chord".
    chord_pitch_out_of_key_prob: Probability of a chord pitch outside the key.

  Returns:
    Array `[12, len(chords)]`; each row sums to one.
  """
  num_in_key = np.zeros([12, len(chords)])
  num_out_of_key = np.zeros([12, len(chords)])
  for key in range(12):
    key_pitches = set((key + offset) % 12 for offset in _KEY_PITCHES)
    for i, pitches in enumerate(chords):
      num_in_key[key, i] = len(pitches & key_pitches)
      num_out_of_key[key, i] = len(pitches - key_pitches)
  mat = ((1 - chord_pitch_out_of_key_prob) ** num_in_key *
         chord_pitch_out_of_key_prob ** num_out_of_key)
  return mat / mat.sum(axis=1)[:, np.newaxis]


def key_chord_viterbi(chord_frame_loglik, key_chord_dist, chord_change_prob,
                      key_change_prob):
  """Use the Viterbi algorithm to infer a sequence of key-chord pairs.

  Args:
    chord_frame_loglik: Array `[num_frames, num_chords]`.
    key_chord_dist: Output of `key_chord_distribution`.
    chord_change_prob: Array `[num_frames]`, probability of a new chord there.
    key_change_prob: Probability of a key change between two frames.

  Returns:
    List of `(key, chord index)`, one per frame.
  """
  num_frames, num_chords = chord_frame_loglik.shape
  prior = np.log(key_chord_dist)
  keys = np.arange(12)[:, np.newaxis]
  stay_index = np.arange(12 * num_chords).reshape(12, num_chords)
  parents = np.zeros([num_frames, 12, num_chords], dtype=np.int32)

  loglik = -np.log(12) + prior + chord_frame_loglik[0]
  for frame in range(1, num_frames):
    same_key = np.log(1 - key_change_prob)
    change = np.log(chord_change_prob[frame])
    # Keep the chord.
    best = loglik + same_key + np.log(1 - chord_change_prob[frame])
    parent = stay_index.copy()
    # New chord in the same key.
    previous = loglik.argmax(axis=1)[:, np.newaxis]
    option = loglik[keys, previous] + same_key + change + prior
    better = option > best
    best = np.where(better, option, best)
    parent = np.where(better, stay_index[keys, previous], parent)
    # New key: the chord depends only on the key.
    previous = loglik.argmax()
    option = loglik.flat[previous] + np.log(key_change_prob / 11) + prior
    better = option > best
    best = np.where(better, option, best)
    parents[frame] = np.where(better, previous, parent)
    loglik = best + chord_frame_loglik[frame]

  path = [int(loglik.argmax())]
  for frame in range(num_frames - 1, 0, -1):
    path.append(int(parents[frame].flat[path[-1]]))
  return [divmod(index, num_chords) for index in path[::-1]]
