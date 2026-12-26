"""
Check that a change of the code does not change the transcription.

    python tools/compare_reference.py --save --package <folder of the old code>
    python tools/compare_reference.py --quick
    python tools/compare_reference.py --full

Results are compared at two levels: the events of each segment (what the model
and the decoder give), and the final events (after the segments are joined).
"""
import argparse
import sys
import time
from pathlib import Path

import common

# (start, duration) in seconds
EXCERPT = (30, 30)
N_EXCERPTS = 3


def compareEvents(old, new, tolerance):
    """ returns a list of differences and the largest time difference """
    # the order of simultaneous events is not significant
    key = lambda n: (n[2], n[0], n[1])
    old, new = sorted(old, key=key), sorted(new, key=key)
    differences = []
    maxDeviation = 0.0

    i = j = 0
    while i < len(old) or j < len(new):
        a = old[i] if i < len(old) else None
        b = new[j] if j < len(new) else None

        if a is not None and b is not None and a[2] == b[2] and abs(a[0]-b[0]) <= tolerance:
            deviation = max(abs(a[0]-b[0]), abs(a[1]-b[1]))
            maxDeviation = max(maxDeviation, deviation)
            if deviation > tolerance or a[3:] != b[3:]:
                differences.append(("changed", a, b))
            i, j = i+1, j+1
        elif b is None or (a is not None and key(a) < key(b)):
            differences.append(("missing", a, None))
            i += 1
        else:
            differences.append(("added", None, b))
            j += 1

    return differences, maxDeviation


def compareResults(old, new, tolerance):
    oldSegments, newSegments = [list(r["segments"]) for r in (old, new)]
    # an empty last segment may be skipped
    n = max(len(oldSegments), len(newSegments))
    for segments in (oldSegments, newSegments):
        segments.extend([] for _ in range(n-len(segments)))

    raw = []
    maxDeviation = 0.0
    for idx, (a, b) in enumerate(zip(oldSegments, newSegments)):
        differences, deviation = compareEvents(a, b, tolerance)
        raw.extend((idx,)+d for d in differences)
        maxDeviation = max(maxDeviation, deviation)

    final, deviation = compareEvents(old["events"], new["events"], tolerance)
    return raw, final, max(maxDeviation, deviation)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--audio", nargs="+", default=[common.LOCAL/"recordings", common.LOCAL/"scored"],
                        help="folders of audio files")
    parser.add_argument("--package", default=common.ROOT, help="folder that contains the transkun package to run")
    parser.add_argument("--reference", default=common.LOCAL/"reference", type=Path)
    parser.add_argument("--output", default=common.LOCAL/"current", type=Path, help="where new results are written")
    parser.add_argument("--save", action="store_true", help="write the reference instead of comparing with it")
    parser.add_argument("--quick", action="store_true", help="only a few excerpts")
    parser.add_argument("--full", action="store_true", help="only the whole files")
    parser.add_argument("--tolerance", type=float, default=0.0005, help="in seconds, DEFAULT: 0.0005")
    parser.add_argument("--show", type=int, default=5, help="number of differences printed for each file")
    args = parser.parse_args()

    files = common.findAudio(args.audio)
    if not files:
        sys.exit("no audio found in " + ", ".join(map(str, args.audio)))

    jobs = []
    if not args.full:
        step = max(1, len(files)//N_EXCERPTS)
        jobs += [("quick", p, *EXCERPT) for p in files[::step][:N_EXCERPTS]]
    if not args.quick:
        jobs += [("full", p, 0, None) for p in files]

    model = common.loadModel(args.package)
    target = args.reference if args.save else args.output
    failed = 0

    for kind, path, start, duration in jobs:
        name = "{}/{}.json".format(kind, path.stem)
        t1 = time.time()
        result = common.transcribe(model, common.readAudio(path, model.fs, start, duration))
        elapsed = time.time()-t1
        common.save(target/name, result)

        if args.save:
            print("saved  {} ({} events, {:.0f}s)".format(name, len(result["events"]), elapsed), flush=True)
            continue

        if not (args.reference/name).exists():
            failed += 1
            print("NO REFERENCE  {}".format(name), flush=True)
            continue

        raw, final, maxDeviation = compareResults(common.load(args.reference/name), result, args.tolerance)
        same = not raw and not final
        failed += not same
        print("{}  {} ({} events, {:.0f}s) segments: {} differences, final: {} differences, times within {:.4f} ms".format(
            "same     " if same else "DIFFERENT", name, len(result["events"]), elapsed,
            len(raw), len(final), maxDeviation*1000), flush=True)
        for difference in final[:args.show]:
            print("    ", *difference)

    if not args.save:
        print("{} of {} identical".format(len(jobs)-failed, len(jobs)))
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
