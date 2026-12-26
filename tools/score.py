"""
Score saved transcriptions against known notes.

    python tools/score.py                     # the reference
    python tools/score.py local/current       # the last run of compare_reference.py

Each audio file of the scored folder needs a MIDI file with the same name. The
shipped model does not extend notes with the pedal, so the known notes are not
extended either.
"""
import argparse
import sys
import warnings
from pathlib import Path

import numpy as np

import common

sys.path.insert(0, str(common.ROOT))

COLUMNS = [("note", "onset"),
           ("note+offset", "+offset"),
           ("note+velocity+offset", "+off+vel"),
           ("pedal64", "pedal"),
           ("pedal64+offset", "pedal+off")]


def scoreEvents(events, midiPath, begin=-float("inf"), end=float("inf")):
    """ only the events that start between begin and end are compared """
    from transkun.Data import Note, parseMIDIFile
    from transkun.Evaluation import compareTranscription

    truth = [n for n in parseMIDIFile(str(midiPath), extendSustainPedal=False) if begin <= n.start < end]
    # copied, because the evaluation may modify the notes
    estimated = [Note(*e) for e in events if begin <= e[0] < end]
    return compareTranscription(estimated, truth, splitPedal=True, computeDeviations=True)


def f1(metrics, key):
    return metrics[key][2]*100 if key in metrics else float("nan")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("results", nargs="?", default=common.LOCAL/"reference", type=Path)
    parser.add_argument("--scored", default=common.LOCAL/"scored", type=Path, help="folder of audio and MIDI pairs")
    args = parser.parse_args()
    warnings.filterwarnings("ignore")

    print("{:34s}".format("F1 (%)") + "".join("{:>11s}".format(title) for _, title in COLUMNS) + "   median onset error")
    rows = []
    for audio in common.findAudio([args.scored]):
        saved = args.results/"full"/(audio.stem+".json")
        if not saved.exists():
            print("{:34s} not transcribed yet".format(audio.stem))
            continue
        metrics = scoreEvents(common.load(saved)["events"], audio.with_suffix(".mid"))
        row = [f1(metrics, key) for key, _ in COLUMNS]
        rows.append(row)
        error = np.median([d[1] for d in metrics["deviations"]])*1000
        print("{:34s}".format(audio.stem) + "".join("{:11.2f}".format(v) for v in row) + "   {:+.1f} ms".format(error))

    if rows:
        print("{:34s}".format("mean") + "".join("{:11.2f}".format(v) for v in np.nanmean(rows, axis=0)))


if __name__ == "__main__":
    main()
