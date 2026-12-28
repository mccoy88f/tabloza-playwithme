"""python -m tabloza_playwithme brano.mid -> {"chords": [{"t": secondi, "chord": "C/E"}, ...]}"""
import json
import sys

from .core import recognize


def main():
    if len(sys.argv) != 2:
        sys.exit("Uso: python -m tabloza_playwithme <brano.mid>")
    events, last = [], None
    for chord in recognize(sys.argv[1]):
        if chord.name != last:
            events.append({"t": round(chord.start, 3), "chord": chord.name})
            last = chord.name
    print(json.dumps({"chords": events}))


if __name__ == "__main__":
    main()
