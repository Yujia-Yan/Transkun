"""
Transcribe a piano while it is being played.

    from transkun.transcribe import loadModel
    from transkun.Live import LiveTranscriber

    live = LiveTranscriber(loadModel())
    while playing:
        for event in live.feed(newSamples):     # everything recorded since the last call
            print(event.type, event.time, event.pitch)
    for event in live.stop():
        print(event.type, event.time, event.pitch)
"""
from collections import defaultdict
from dataclasses import dataclass
from typing import Optional

import torch

from .Data import Note
from .Util import makeFrame


@dataclass
class LiveEvent:
    """
    type -- noteOn, noteOff, pedalOn or pedalOff
    time -- when it has been played, in seconds since the beginning. It is always earlier than the
            moment at which the event is sent
    pitch -- the MIDI pitch, or a negative number for a pedal: -64 is the sustain pedal, -67 is the soft pedal
    velocity -- only for noteOn
    """
    type: str
    time: float
    pitch: int
    velocity: Optional[int] = None


class EventTracker:
    """
    Turn successive readings of the last seconds into events that are only sent once.

    The latest notes of a reading are not certain, as the model does not know what follows them:
    - a note that is still held often looks finished, because nothing is heard after it. This false end moves
      with each reading, so an end is only sent when it is older than endDelay
    - the start of a note is reliable much earlier, after startDelay
    - what has been sent can not be taken back. A note that is found too late, after maxDelay, is left out

    All times are in seconds.
    """
    def __init__(self, startDelay = 0.05, endDelay = 0.25, maxDelay = 1.0, sameStart = 0.07, lostDelay = 0.4):
        self.startDelay = startDelay
        self.endDelay = endDelay
        self.maxDelay = maxDelay

        # two readings of the same note can differ by this time
        self.sameStart = sameStart

        # a held note that is not found anymore is released after this time
        self.lostDelay = lostDelay

        # the notes that are held, and when they have been found for the last time
        self.held = {}
        self.lastSeen = {}

        # the start of the last note that has been sent, for each pitch
        self.lastStart = {}

        self.lastUpdate = 0.0

    def update(self, notes, now, final = False):
        """
        notes -- the notes of this reading, with absolute times. hasOffset is False for the ones that are not
                 finished, and hasOnset is False for the ones that started before what the model can hear
        now -- the time at which the sound that has been read ends
        final -- nothing follows, so there is no reason to wait
        returns the new events, sorted by time
        """
        startDelay, endDelay = (0, 0) if final else (self.startDelay, self.endDelay)

        tracks = defaultdict(list)
        for n in sorted(notes, key = lambda n: (n.start, n.end)):
            tracks[n.pitch].append(n)

        events = []
        for pitch in sorted(set(tracks) | set(self.held)):
            track = tracks[pitch]

            if pitch in self.held:
                self._followHeld(track, pitch, now, endDelay, events)

            for n in track:
                isNew = n.hasOnset and n.start > self.lastStart.get(pitch, -float("inf"))+self.sameStart
                if not isNew or not self.lastUpdate-self.maxDelay <= n.start <= now-startDelay:
                    continue

                if pitch in self.held:
                    self._release(pitch, min(self.held[pitch].end, n.start), events)

                self._send("On", n.start, pitch, events, n.velocity)
                self.held[pitch] = Note(n.start, n.end, pitch, n.velocity)
                self.lastStart[pitch] = n.start
                self.lastSeen[pitch] = now

                if n.hasOffset and n.end <= now-endDelay:
                    self._release(pitch, n.end, events)

        self.lastUpdate = now
        return self._sorted(events)

    def close(self):
        """ release everything that is still held """
        events = []
        for pitch in sorted(self.held):
            self._release(pitch, self.held[pitch].end, events)
        return self._sorted(events)

    def _followHeld(self, track, pitch, now, endDelay, events):
        held = self.held[pitch]
        same = None
        for n in track:
            # found again, or it started before what the model can hear
            if abs(n.start-held.start) <= self.sameStart or n.start < held.start < n.end-self.sameStart \
                    or (not n.hasOnset and n.end > held.start+self.sameStart):
                same = n

        if same is not None:
            held.end = same.end
            self.lastSeen[pitch] = now
            finished = same.hasOffset and same.end <= now-endDelay
        else:
            finished = now-self.lastSeen[pitch] > self.lostDelay

        if finished:
            self._release(pitch, held.end, events)

    def _release(self, pitch, end, events):
        held = self.held.pop(pitch)
        self._send("Off", max(end, held.start+0.01), pitch, events)

    def _send(self, action, time, pitch, events, velocity = None):
        kind = "note" if pitch >= 0 else "pedal"
        events.append(LiveEvent(kind+action, time, pitch, velocity if kind == "note" else None))

    def _sorted(self, events):
        # a note that is played again is released first
        return sorted(events, key = lambda e: (e.time, e.type.endswith("On"), e.pitch))


class LiveTranscriber:
    def __init__(self, model, updateInterval = 0.1, **options):
        """
        model -- a model returned by loadModel()
        updateInterval -- the least amount of new sound, in seconds, that is worth reading the music again
        options -- the arguments of EventTracker
        """
        self.model = model
        self.fs = model.fs
        self.tracker = EventTracker(**options)

        # the last seconds of sound, that begin with silence
        self.windowSize = round(model.segmentSizeInSecond*model.fs)
        self.window = None

        self.minStep = max(1, round(updateInterval*model.fs))
        # when the caller is late, the notes must still be found before they leave the window
        self.maxStep = self.windowSize//4

        self.pending = []
        self.nPending = 0
        self.nSample = 0

    def feed(self, samples):
        """
        samples -- the new samples as floating point numbers, with shape [nSample] or [nSample, nChannel]
        returns the list of the new events
        """
        samples = torch.as_tensor(samples, dtype = torch.float32)
        if samples.dim() == 1:
            samples = samples.unsqueeze(-1)

        self.pending.append(samples.transpose(0, 1))
        self.nPending += samples.shape[0]

        if self.nPending < self.minStep:
            return []
        return self._readPending()

    def stop(self):
        """ returns the last events. All the notes and pedals are released """
        return self._readPending(final = True) + self.tracker.close()

    def _readPending(self, final = False):
        samples = torch.cat(self.pending, dim = -1) if self.nPending > 0 else None
        self.pending = []
        self.nPending = 0

        events = []
        if samples is not None:
            chunks = samples.split(self.maxStep, dim = -1)
            for i, chunk in enumerate(chunks):
                self._append(chunk)
                events += self._update(final and i == len(chunks)-1)
        elif final and self.window is not None:
            events += self._update(final)
        return events

    def _append(self, chunk):
        if self.window is None:
            self.window = torch.zeros(chunk.shape[0], self.windowSize)
        self.window = torch.cat([self.window[:, chunk.shape[1]:], chunk], dim = -1)
        self.nSample += chunk.shape[1]

    @torch.no_grad()
    def _update(self, final):
        now = self.nSample/self.fs
        beginTime = now-self.windowSize/self.fs

        notes = self._read()
        for n in notes:
            n.start += beginTime
            n.end += beginTime

        return self.tracker.update(notes, now, final)

    def _read(self):
        """ the notes in the window, with times that are relative to its beginning """
        frames = makeFrame(self.window.to(self.model.getDevice()), self.model.hopSize, self.model.windowSize)
        notes, _ = self.model.transcribeFrames(frames.unsqueeze(0),
                                               lastFrameIdx = round(self.windowSize/self.model.hopSize))
        return notes[0]
