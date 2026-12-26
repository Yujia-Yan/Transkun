"""
Play recordings as if they were live, and compare what is sent with the normal mode.

    python tools/benchmark_live.py local/scored
    python tools/benchmark_live.py local/scored --part 1/3     # in several processes...
    python tools/benchmark_live.py local/scored --report       # ...then all the results together
    python tools/benchmark_live.py local/scored --realtime     # the real delays, with nothing else running

The transcriber only gets the sound up to the present moment. Without --realtime, there is an update every
0.2 s of music, and the benchmark tells how much sound was needed after an event before it was sent. With
--realtime, an update begins when the previous one ends, as in real use, and the delays contain the computing
time. Each audio file needs a MIDI file with the same name to be scored.

--condition makes the recordings sound as if they were made in less good conditions, for example with
--condition phone+fan. They are described in conditions.py. --detune does the same for a piano that is out of tune.
"""
import argparse
import sys
import time
import warnings
from pathlib import Path

import numpy as np

import common
import conditions
from score import COLUMNS, f1, scoreEvents

# the notes at the borders of an excerpt are cut, they are not counted (seconds)
MARGIN = (0.25, 1.0)

# the shortest time between two updates in real time (s)
MIN_STEP = 0.1


def playLive(live, audio, step=None):
    """
    step -- the time between two updates. When it is not given, they follow each other as fast as possible
    returns {"events": [type, time, pitch, velocity, when it is sent], "updates": the time taken by each one}
    """
    sent, updates = [], []

    begin = 0
    while begin < len(audio):
        # the sound that has been recorded during the previous update
        duration = step or max(MIN_STEP, updates[-1] if updates else 0)
        end = min(begin+round(duration*live.fs), len(audio))

        t1 = time.perf_counter()
        events = live.feed(audio[begin:end])
        updates.append(time.perf_counter()-t1)

        now = end/live.fs + (0 if step else updates[-1])
        sent += [[e.type, e.time, e.pitch, e.velocity, now] for e in events]
        begin = end

    sent += [[e.type, e.time, e.pitch, e.velocity, len(audio)/live.fs] for e in live.stop()]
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


def degrade(audio, fs, condition=None, cents=0):
    """
    cents -- how much the pitch is raised. The music is then faster by a small amount
    returns the audio, and how much faster it is
    """
    speed = 2**(cents/1200)
    if cents:
        import soxr
        import torch
        audio = torch.from_numpy(soxr.resample(audio.numpy(), fs*speed, fs))
    if condition:
        audio = conditions.apply(condition, audio, fs)
    return audio, speed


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


def report(files, folder, model, realtime=False):
    print("F1 (%), live / normal".ljust(34) + "".join("{:>14s}".format(title) for _, title in COLUMNS)
          + "   false notes | {} in ms, half and 95% of the events: start, end, pedal | update, longest one".format(
              "delay" if realtime else "sound needed"))
    rows = []
    allDelays = [[], [], []]

    for path in files:
        saved = folder/(path.stem+".json")
        if not saved.exists():
            print("{:34s} not played yet".format(path.stem[:33]))
            continue

        result = common.load(saved)
        start, speed = result["start"], result.get("speed", 1)
        begin, end = start+result.get("warmup", 0)+MARGIN[0], start+result["duration"]*speed-MARGIN[1]

        def inFile(events):
            """ with the times of the original file """
            return [[t1*speed+start, t2*speed+start, *rest] for t1, t2, *rest in events]

        live = inFile(pairEvents(result["events"]))
        normal = inFile(result["normal"]) if "normal" in result else normalEvents(model, path)
        metrics = [scoreEvents(events, path.with_suffix(".mid"), begin, end) for events in (live, normal)]
        row = [[f1(m, key) for key, _ in COLUMNS] for m in metrics]
        falseNotes = 100*(1-metrics[0]["note"][0])

        current = [delays(result, "On"), delays(result, "Off"), delays(result, "On", True)+delays(result, "Off", True)]
        for a, b in zip(allDelays, current):
            a += b
        updates = [np.median(result["updates"]), max(result["updates"][1:] or [0])]
        rows.append(np.concatenate([np.array(row).flatten(), [falseNotes], updates]))

        print(path.stem[:33].ljust(34) + "".join("{:7.1f}/{:6.1f}".format(a, b) for a, b in zip(*row))
              + "{:13.1f}% | ".format(falseNotes) + "  ".join(describe(d) for d in current)
              + " | {:4.0f} {:4.0f} ms".format(*[1000*v for v in updates]))

    if rows:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            mean = np.nanmean(rows, axis=0)
        n = len(COLUMNS)
        print("mean".ljust(34) + "".join("{:7.1f}/{:6.1f}".format(a, b) for a, b in zip(mean[:n], mean[n:2*n]))
              + "{:13.1f}% | ".format(mean[-3]) + "  ".join(describe(d) for d in allDelays)
              + " | {:4.0f} {:4.0f} ms".format(*[1000*v for v in mean[-2:]]))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folder", nargs="?", default=common.LOCAL/"scored", type=Path, help="audio and MIDI pairs")
    parser.add_argument("--name", default="current", help="name under which the results are saved")
    parser.add_argument("--start", type=float, default=45, help="beginning of the excerpt (s), DEFAULT: 45")
    parser.add_argument("--duration", type=float, default=24, help="length of the excerpt (s), DEFAULT: 24")
    parser.add_argument("--warmup", type=float, default=0,
                        help="how much is played before the excerpt, without being scored (s). The loudness of the "
                             "music is not known at the beginning, DEFAULT: 0")
    parser.add_argument("--condition", help="one of {}, or several joined by +".format(", ".join(conditions.CONDITIONS)))
    parser.add_argument("--detune", type=float, default=0, help="how much the pitch is raised, in cents")
    parser.add_argument("--step", type=float, default=0.2, help="time between two updates (s), DEFAULT: 0.2")
    parser.add_argument("--realtime", action="store_true", help="measure the real delays, instead of --step")
    parser.add_argument("--exact", action="store_true", help="compute the whole window for each update, it is slow")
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
        from transkun.Live import LiveTranscriber
        for path in files:
            start = max(0, args.start-args.warmup)
            warmup = args.start-start
            audio = common.readAudio(path, model().fs, start, args.duration+warmup)
            audio, speed = degrade(audio, model().fs, args.condition, args.detune)
            live = LiveTranscriber(model(), updateInterval=0, incremental=not args.exact)
            result = playLive(live, audio, None if args.realtime else args.step)
            if args.condition or args.detune:
                result["normal"] = common.transcribe(model(), audio)["events"]
            else:
                normalEvents(model, path)
            common.save(folder/(path.stem+".json"),
                        {"start": start, "warmup": warmup, "duration": len(audio)/model().fs, "speed": speed, **result})

    report(files, folder, model, args.realtime)


if __name__ == "__main__":
    main()
