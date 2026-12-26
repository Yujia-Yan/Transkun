"""
Measure the speed and the memory of a transcription.

    python tools/benchmark.py song.mp3
    python tools/benchmark.py song.mp3 --package <folder of the old code> .

With several packages, each one runs in its own process and they take turns, so
that heat and other programs affect them equally.
"""
import argparse
import json
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

import common

# timed parts of the model. The rest is the scoring, the decoding and the joining.
PARTS = {"mel spectrogram": "framewiseFeatureExtractor",
         "network": "backbone",
         "velocity and offsets": ("velocityPredictor", "refinedOFPredictor")}
REST = "scoring, decoding, joining"


def peakMemory():
    """ in GB """
    try:
        import resource
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return peak/(2**30 if sys.platform == "darwin" else 2**20)
    except ImportError:
        import psutil
        return psutil.Process().memory_info().peak_wset/2**30


def powerState():
    try:
        import psutil
        battery = psutil.sensors_battery()
        return "unknown" if battery is None else "mains" if battery.power_plugged else "BATTERY, results may be low"
    except ImportError:
        return "unknown"


def measure(args):
    """ runs in its own process and prints one line of JSON """
    import torch
    model = common.loadModel(args.package[0], args.threads)
    audio = common.readAudio(args.audio, model.fs, args.start, args.duration)

    times = defaultdict(float)

    def timed(module, name):
        forward = module.forward

        def run(*a, **k):
            t1 = time.perf_counter()
            result = forward(*a, **k)
            times[name] += time.perf_counter()-t1
            return result
        module.forward = run

    for name, attributes in PARTS.items():
        for attribute in [attributes] if isinstance(attributes, str) else attributes:
            timed(getattr(model, attribute), name)

    # the first run is slower
    model.transcribe(audio[:2*model.fs])
    times.clear()

    t1 = time.perf_counter()
    events = model.transcribe(audio)
    total = time.perf_counter()-t1
    times[REST] = total-sum(times.values())

    print(json.dumps({"total": total, "times": times, "duration": len(audio)/model.fs, "events": len(events),
                      "memory": peakMemory(), "threads": torch.get_num_threads()}))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("audio")
    parser.add_argument("--package", nargs="+", default=[str(common.ROOT)],
                        help="folders that contain a transkun package, the first one is the baseline")
    parser.add_argument("--start", type=float, default=0)
    parser.add_argument("--duration", type=float)
    parser.add_argument("--threads", type=int, help="DEFAULT: chosen by torch")
    parser.add_argument("--repeat", type=int, default=2)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()

    if args.worker:
        return measure(args)

    print("power:", powerState())
    runs = defaultdict(list)
    for _ in range(args.repeat):
        for package in args.package:
            command = [sys.executable, __file__, args.audio, "--worker", "--package", package, "--start", str(args.start)]
            if args.duration is not None:
                command += ["--duration", str(args.duration)]
            if args.threads is not None:
                command += ["--threads", str(args.threads)]
            out = subprocess.run(command, capture_output=True, text=True)
            if out.returncode:
                sys.exit(out.stderr)
            runs[package].append(json.loads(out.stdout.splitlines()[-1]))

    baseline = min(r["total"] for r in runs[args.package[0]])
    for package in runs:
        best = min(runs[package], key=lambda r: r["total"])
        print("\n{}".format(Path(package).resolve()))
        print("  {:.1f}s for {:.0f}s of music ({:.2f}x), {:.2f}x the speed of the baseline".format(
            best["total"], best["duration"], best["total"]/best["duration"], baseline/best["total"]))
        print("  all runs: {}".format(", ".join("{:.1f}s".format(r["total"]) for r in runs[package])))
        print("  {} events, peak memory {:.2f} GB, {} threads".format(best["events"], best["memory"], best["threads"]))
        for name, t in sorted(best["times"].items(), key=lambda x: -x[1]):
            print("    {:28s}{:7.2f}s {:4.0f}%".format(name, t, 100*t/best["total"]))


if __name__ == "__main__":
    main()
