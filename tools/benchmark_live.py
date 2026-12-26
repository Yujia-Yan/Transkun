"""
Play recordings as if they were live, and compare what is sent with the normal mode.

    python tools/benchmark_live.py local/scored
    python tools/benchmark_live.py local/scored --part 1/3     # in several processes...
    python tools/benchmark_live.py local/scored --report       # ...then all the results together

The transcriber only gets the sound up to the present moment. For each event, the benchmark keeps how much
sound was needed after it before it was sent. The time for computing the update has to be added, see the last
column. Each audio file needs a MIDI file with the same name to be scored.
"""
import argparse
import sys
import time
import warnings
from pathlib import Path

import numpy as np

import common
from score import COLUMNS, f1, scoreEvents

# the notes at the borders of an excerpt are cut, they are not counted (seconds)
MARGIN = (0.25, 1.0)


def playLive(model, audio, step, **options):
    """
    returns {"events": [type, time, pitch, velocity, when it is sent], "updates": the time taken by each one}
    """
    from transkun.Live import LiveTranscriber

    live = LiveTranscriber(model, updateInterval=0, **options)
    size = round(step*model.fs)
    sent, updates = [], []

    for begin in range(0, len(audio), size):
        t1 = time.perf_counter()
        events = live.feed(audio[begin:begin+size])
        updates.append(time.perf_counter()-t1)
        now = min(begin+size, len(audio))/model.fs
        sent += [[e.type, e.time, e.pitch, e.velocity, now] for e in events]

    sent += [[e.type, e.time, e.pitch, e.velocity, len(audio)/model.fs] for e in live.stop()]
    return {"events": sent, "updates": updates}


def pairEvents(events):
    """ the notes made of the events that have been sent, in the same format as common.packNote """
    notes, held = [], {}
    for kind, t, pitch, velocity, _ in events:
        if kind.endswith("On"):
            assert pitch not in held, "started twice"
            held[pitch] = [t, None, pitch, 127 if velocity is None else velocity, True, True]
        else:
            note = held.pop(pitch)
            note[1] = t
            notes.append(note)
    assert not held, "never released"
    return sorted(notes)


def normalEvents(model, path):
    """ what the normal mode gives for the whole file, computed only once """
    for folder in (common.LOCAL/"reference"/"full", common.LOCAL/"live"/"normal"):
        saved = folder/(path.stem+".json")
        if saved.exists():
            return common.load(saved)["events"]

    result = common.transcribe(model(), common.readAudio(path, model().fs))
    common.save(saved, {"events": result["events"]})
    return result["events"]


def delays(result, action, pedal=False):
    prefix = "pedal" if pedal else "note"
    return [sent-t for kind, t, _, _, sent in result["events"] if kind == prefix+action]


def describe(values):
    """ median and 95% """
    if not values:
        return "{:>11s}".format("-")
    return "{:5.0f}/{:5.0f}".format(*[1000*v for v in np.percentile(values, [50, 95])])


def report(files, folder, model):
    print("F1 (%), live / normal".ljust(34) + "".join("{:>14s}".format(title) for _, title in COLUMNS)
          + "   false notes | sound needed in ms, half and 95% of the events: start, end, pedal | update")
    rows = []
    allDelays = [[], [], []]

    for path in files:
        saved = folder/(path.stem+".json")
        if not saved.exists():
            print("{:34s} not played yet".format(path.stem[:33]))
            continue

        result = common.load(saved)
        start, end = result["start"], result["start"]+result["duration"]
        begin, end = start+MARGIN[0], end-MARGIN[1]

        live = [[t1+start, t2+start, *rest] for t1, t2, *rest in pairEvents(result["events"])]
        metrics = [scoreEvents(events, path.with_suffix(".mid"), begin, end)
                   for events in (live, normalEvents(model, path))]
        row = [[f1(m, key) for key, _ in COLUMNS] for m in metrics]
        falseNotes = 100*(1-metrics[0]["note"][0])

        current = [delays(result, "On"), delays(result, "Off"), delays(result, "On", True)+delays(result, "Off", True)]
        for a, b in zip(allDelays, current):
            a += b
        update = np.median(result["updates"])
        rows.append(np.concatenate([np.array(row).flatten(), [falseNotes, update]]))

        print(path.stem[:33].ljust(34) + "".join("{:7.1f}/{:6.1f}".format(a, b) for a, b in zip(*row))
              + "{:13.1f}% | ".format(falseNotes) + "  ".join(describe(d) for d in current)
              + " | {:4.0f} ms".format(1000*update))

    if rows:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            mean = np.nanmean(rows, axis=0)
        n = len(COLUMNS)
        print("mean".ljust(34) + "".join("{:7.1f}/{:6.1f}".format(a, b) for a, b in zip(mean[:n], mean[n:2*n]))
              + "{:13.1f}% | ".format(mean[-2]) + "  ".join(describe(d) for d in allDelays)
              + " | {:4.0f} ms".format(1000*mean[-1]))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folder", nargs="?", default=common.LOCAL/"scored", type=Path, help="audio and MIDI pairs")
    parser.add_argument("--name", default="current", help="name under which the results are saved")
    parser.add_argument("--start", type=float, default=45, help="beginning of the excerpt (s), DEFAULT: 45")
    parser.add_argument("--duration", type=float, default=24, help="length of the excerpt (s), DEFAULT: 24")
    parser.add_argument("--step", type=float, default=0.2, help="time between two updates (s), DEFAULT: 0.2")
    parser.add_argument("--only", nargs="+", default=[""], help="only the files that contain one of these texts")
    parser.add_argument("--part", default="1/1", help="which share of the files to play, for example 1/3")
    parser.add_argument("--threads", type=int, help="DEFAULT: chosen by torch")
    parser.add_argument("--report", action="store_true", help="only show the results that are saved")
    args = parser.parse_args()
    warnings.filterwarnings("ignore")

    files = [p for p in common.findAudio([args.folder]) if any(text in p.stem for text in args.only)]
    if not files:
        sys.exit("no audio found in {}".format(args.folder))
    part, nPart = [int(v) for v in args.part.split("/")]
    folder = common.LOCAL/"live"/args.name

    # only loaded when it is needed
    cache = []

    def model():
        if not cache:
            cache.append(common.loadModel(threads=args.threads))
        return cache[0]

    sys.path.insert(0, str(common.ROOT))
    files = files if args.report else files[part-1::nPart]

    if not args.report:
        for path in files:
            audio = common.readAudio(path, model().fs, args.start, args.duration)
            result = playLive(model(), audio, args.step)
            common.save(folder/(path.stem+".json"), {"start": args.start, "duration": len(audio)/model().fs, **result})
            normalEvents(model, path)

    report(files, folder, model)


if __name__ == "__main__":
    main()
