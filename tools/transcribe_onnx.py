"""
A complete transcription with numpy and ONNX Runtime, without PyTorch.

    python -m transkun.exportOnnx exported
    python tools/transcribe_onnx.py exported input.mp3 output.mid

This is the reference for docs/ONNX.md: it follows the same steps, and gives the
same events as the command transkun. It is written to be read and translated to
other languages, not to be the fastest.
"""
import argparse
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# this module only uses the standard library
from transkun.Stitching import joinSegments


class Event:
    def __init__(self, start, end, pitch, velocity, hasOnset, hasOffset):
        self.start = start
        self.end = end
        self.pitch = pitch
        self.velocity = velocity
        self.hasOnset = hasOnset
        self.hasOffset = hasOffset


class Transcriber:
    def __init__(self, folder, network, attributes):
        """
        network    -- a function: features -> ctx, q, k, diag
        attributes -- a function: ctx at both ends of the intervals -> velocity, refinement, presence
        """
        folder = Path(folder)
        self.network = network
        self.attributes = attributes
        self.p = json.loads((folder/"parameters.json").read_text())
        self.windows, self.melFilters = [
            np.fromfile(folder/(name+".f32"), "<f4").reshape(self.p["shapes"][name]) for name in ("windows", "melFilters")]

    # 1. from the samples of a segment to the input of the network
    def computeFeatures(self, segment):
        """ segment: [nChannel, nSample] """
        hop, size, nFrame = self.p["hopSize"], self.p["windowSize"], self.p["nFrame"]

        # frame i is centered on the sample i*hop
        padRight = (nFrame-1)*hop + size//2 - segment.shape[-1]
        x = np.pad(segment, ((0, 0), (size//2, padRight)))
        frames = np.lib.stride_tricks.sliding_window_view(x, size, axis=-1)[:, ::hop]

        # over all the frames together, therefore most samples count several times
        frames = (frames-frames.mean(dtype=np.float64))/(frames.std(dtype=np.float64, ddof=1)+1e-8)
        frames = frames.astype(np.float32)

        result = np.zeros((1, nFrame, self.melFilters.shape[1], len(self.windows)), np.float32)
        for i, window in enumerate(self.windows):
            spectrum = np.fft.rfft(frames*window, norm="ortho")
            power = (spectrum.real**2 + spectrum.imag**2).mean(axis=0)
            result[0, :, :, i] = power@self.melFilters

        eps = self.p["logEps"]
        return ((np.log(result+eps)-math.log(eps))/-math.log(eps)).astype(np.float32)

    # 2. from the output of the network to the best intervals of each pitch
    def decode(self, q, k, diag, startFrames, blockSize=64):
        """ the score of [begin, end] is (end-begin) * <q[end], k[begin]>, and diag for a single frame """
        nTrack, nFrame = diag.shape
        frames = np.arange(nFrame, dtype=np.float32)
        single = np.maximum(diag, 0)
        best = np.zeros((nTrack, nFrame), np.float32)
        best[:, -1] = single[:, -1]
        intervalEnd = np.zeros((nTrack, nFrame), np.int64)

        for blockEnd in range(nFrame-1, 0, -blockSize):
            blockBegin = max(blockEnd-blockSize, 0)
            score = k[:, blockBegin:blockEnd]@q[:, blockBegin+1:].transpose(0, 2, 1)
            score *= frames[None, blockBegin+1:]-frames[blockBegin:blockEnd, None]

            for t in range(blockEnd-1, blockBegin-1, -1):
                candidates = score[:, t-blockBegin, t-blockBegin:]+best[:, t+1:]
                value = candidates.max(axis=1)
                skip = best[:, t+1]
                intervalEnd[:, t] = np.where(value > skip, candidates.argmax(axis=1)+t+1, 0)
                best[:, t] = np.maximum(value, skip)+single[:, t]

        paths = []
        for track in range(nTrack):
            path = []
            t = startFrames[track]
            while t < nFrame-1:
                if diag[track, t] > 0:
                    path.append((t, t))
                end = int(intervalEnd[track, t])
                if end > 0:
                    path.append((t, end))
                t = max(end, t+1)
            if diag[track, -1] > 0:
                path.append((nFrame-1, nFrame-1))
            paths.append(path)
        return paths

    # 3. from the intervals to the events of the segment
    def makeEvents(self, paths, ctx, beginTime, lastFrame):
        tracks = [i for i, path in enumerate(paths) for _ in path]
        intervals = [interval for path in paths for interval in path]
        lastEndFrames = [0]*len(paths)
        if not intervals:
            return [], lastEndFrames

        begins, ends = np.array(intervals).T
        velocity, refinement, presence = self.attributes(np.stack([ctx[tracks, begins], ctx[tracks, ends]], axis=1))

        events = []
        frameDuration = self.p["hopSize"]/self.p["fs"]
        lastTrack = None
        for i, (track, (begin, end)) in enumerate(zip(tracks, intervals)):
            if track != lastTrack:
                lastTrack, previousEnd = track, 0
            start = max((begin+float(refinement[i, 0]))*frameDuration, previousEnd)
            stop = max((end+float(refinement[i, 1]))*frameDuration, start+1e-8)
            previousEnd = stop

            # an event that touches the limit of the segment may continue outside of it
            hasOnset = begin > 0 or bool(presence[i, 0] > 0)
            hasOffset = end < lastFrame or bool(presence[i, 1] > 0)
            if hasOffset:
                lastEndFrames[track] = end
            events.append(Event(max(start+beginTime, 0), max(stop+beginTime, start+beginTime, 0),
                                self.p["pitches"][track], int(velocity[i]), hasOnset, hasOffset))
        return events, lastEndFrames

    # 4. cut the audio into segments, and join their events
    def transcribe(self, audio):
        """ audio: [nSample, nChannel], at the sampling rate of the model """
        fs, hop = self.p["fs"], self.p["hopSize"]
        size, step = self.p["segmentSizeInSecond"], self.p["segmentHopSizeInSecond"]
        nSegment = math.ceil(size*fs)
        nStep = math.ceil(step*fs/hop)*hop
        nPad = math.ceil((size-step)*fs)
        x = np.pad(audio.T, ((0, 0), (nPad, nPad+nSegment)))

        startFrames = [math.floor((size-step)*fs/hop)]*len(self.p["pitches"])
        segments = []
        for i in range(0, max(nPad+len(audio), 1), nStep):
            ctx, q, k, diag = self.network(self.computeFeatures(x[:, i:i+nSegment]))
            beginTime = i/fs-(size-step)
            events, lastEndFrames = self.makeEvents(self.decode(q, k, diag, startFrames), ctx, beginTime, round(nSegment/hop))
            segments.append((beginTime, events))

            # the next segment starts after the last complete event of each pitch
            startFrames = [max(end-nStep//hop, 0) for end in lastEndFrames]

        events = sorted(joinSegments(segments), key=lambda e: (e.start, e.end, e.pitch))

        # an event ends at the latest when the next one of the same pitch starts
        last = {}
        for e in events:
            if e.pitch in last:
                last[e.pitch].end = min(last[e.pitch].end, e.start)
            last[e.pitch] = e
        return [e for e in events if e.start < e.end]


def load(folder):
    import onnxruntime
    functions = []
    for name in ("network", "attributes"):
        session = onnxruntime.InferenceSession(str(Path(folder)/(name+".onnx")), providers=["CPUExecutionProvider"])
        inputName = session.get_inputs()[0].name
        functions.append(lambda x, session=session, inputName=inputName: session.run(None, {inputName: x}))
    return Transcriber(folder, *functions)


def readAudio(path, fs):
    out = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-vn", "-ac", "2", "-ar", str(fs), "-f", "f32le", "-"],
                         capture_output=True, check=True).stdout
    return np.frombuffer(out, "<f4").reshape(-1, 2)


def writeMidi(events, path):
    """ the pitches below zero are pedals: -64 is the sustain pedal, -67 is the soft pedal """
    import pretty_midi
    midi = pretty_midi.PrettyMIDI(resolution=960)
    piano = pretty_midi.Instrument(program=0)
    for e in events:
        if e.pitch > 0:
            piano.notes.append(pretty_midi.Note(e.velocity, e.pitch, e.start, e.end))
        else:
            piano.control_changes.append(pretty_midi.ControlChange(-e.pitch, e.velocity, e.start))
            piano.control_changes.append(pretty_midi.ControlChange(-e.pitch, 0, e.end))
    midi.instruments.append(piano)
    midi.write(str(path))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folder", help="the folder written by transkun.exportOnnx")
    parser.add_argument("audioPath")
    parser.add_argument("outPath")
    args = parser.parse_args()

    transcriber = load(args.folder)
    writeMidi(transcriber.transcribe(readAudio(args.audioPath, transcriber.p["fs"])), args.outPath)
    assert "torch" not in sys.modules


if __name__ == "__main__":
    main()
