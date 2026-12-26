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
from .LiveReader import IncrementalReader, WindowReader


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
    - a note that is still held often looks finished, because nothing is heard after it. An end is sent when the
      model is much more certain of it than of a note that is not finished, and at the latest after maxEndDelay
    - the start of a note is reliable very early. The velocity is not, that is why it is sent after startDelay
    - an overtone can be mistaken for a note, above all at the beginning, when the sound of the piano is not known
      yet. A note that does not improve the solution much is only sent if it is still there after maxStartDelay
    - what has been sent can not be taken back. A note that is found too late, after maxDelay, is left out

    All times are in seconds.
    """
    def __init__(self, startDelay = 0.1, startCertainty = 1, maxStartDelay = 0.8,
                 endDelay = 0.1, endCertainty = 4, maxEndDelay = 0.55, unknownEndDelay = 0.25,
                 maxDelay = 1.0, sameStart = 0.07, lostDelay = 0.4):
        self.maxDelay = maxDelay

        # a start that is older than startDelay is sent if its certainty is above startCertainty. This only
        # concerns the notes, since the pedals have no overtones
        self.startDelay = startDelay
        self.startCertainty = startCertainty
        self.maxStartDelay = maxStartDelay

        # the same for the ends
        self.endDelay = endDelay
        self.endCertainty = endCertainty
        self.maxEndDelay = maxEndDelay

        # used when the reader does not know the certainty
        self.unknownEndDelay = unknownEndDelay

        # two readings of the same note can differ by this time
        self.sameStart = sameStart

        # a held note that is not found anymore is released after this time
        self.lostDelay = lostDelay

        # the notes that are held, and when they have been found for the last time
        self.held = {}
        self.lastSeen = {}

        # the start and the end of the last note that has been sent, for each pitch
        self.lastStart = {}
        self.lastEnd = {}

        self.lastUpdate = 0.0

    def update(self, notes, now, final = False):
        """
        notes -- the notes of this reading, see HeardNote. hasOffset is False for the ones that are not finished,
                 and hasOnset is False for the ones that started before what the model can hear
        now -- the time at which the sound that has been read ends
        final -- nothing follows, so there is no reason to wait
        returns the new events, sorted by time
        """
        tracks = defaultdict(list)
        for n in sorted(notes, key = lambda n: (n.start, n.end)):
            tracks[n.pitch].append(n)

        events = []
        for pitch in sorted(set(tracks) | set(self.held)):
            track = tracks[pitch]

            if pitch in self.held:
                self._followHeld(track, pitch, now, final, events)

            for n in track:
                if not self._isNew(n) or n.start < self.lastUpdate-self.maxDelay or not self._isStarted(n, now, final):
                    continue

                if pitch in self.held:
                    self._release(pitch, min(self.held[pitch].end, n.start), events)

                start = max(n.start, self.lastEnd.get(pitch, 0))
                self._send("On", start, pitch, events, n.velocity)
                self.held[pitch] = Note(start, n.end, pitch, n.velocity)
                self.lastStart[pitch] = start
                self.lastSeen[pitch] = now

                if self._isFinished(n, now, final):
                    self._release(pitch, n.end, events)

        self.lastUpdate = now
        return self._sorted(events)

    def close(self):
        """ release everything that is still held """
        events = []
        for pitch in sorted(self.held):
            self._release(pitch, self.held[pitch].end, events)
        return self._sorted(events)

    def _isNew(self, note):
        """ a note that has already been sent can be read again as several shorter ones, which are not new """
        previousStart = self.lastStart.get(note.pitch, -float("inf"))
        previousEnd = self.lastEnd.get(note.pitch, -float("inf"))
        return note.hasOnset and note.start > previousStart+self.sameStart and note.start > previousEnd-self.sameStart

    def _isStarted(self, note, now, final):
        """ whether the start of a note can be sent """
        certain = note.pitch < 0 or note.startCertainty is None or note.startCertainty >= self.startCertainty
        return final or now-note.start >= (self.startDelay if certain else self.maxStartDelay)

    def _isFinished(self, note, now, final):
        """ whether the end of a note can be sent """
        if final or not note.hasOffset:
            return note.hasOffset

        if note.endCertainty is None:
            delay = self.unknownEndDelay
        else:
            delay = self.endDelay if note.endCertainty >= self.endCertainty else self.maxEndDelay
        return now-note.end >= delay

    def _followHeld(self, track, pitch, now, final, events):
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
            release = self._isFinished(same, now, final)
        else:
            release = now-self.lastSeen[pitch] > self.lostDelay

        if release:
            self._release(pitch, held.end, events)

    def _release(self, pitch, end, events):
        held = self.held.pop(pitch)
        end = max(end, held.start+0.01)
        self._send("Off", end, pitch, events)
        self.lastEnd[pitch] = end

    def _send(self, action, time, pitch, events, velocity = None):
        kind = "note" if pitch >= 0 else "pedal"
        events.append(LiveEvent(kind+action, time, pitch, velocity if kind == "note" else None))

    def _sorted(self, events):
        # a note that is played again is released first
        return sorted(events, key = lambda e: (e.time, e.type.endswith("On"), e.pitch))


class LiveTranscriber:
    def __init__(self, model, updateInterval = 0.1, incremental = None, **options):
        """
        model -- a model returned by loadModel()
        updateInterval -- the least amount of new sound, in seconds, that is worth reading the music again
        incremental -- only compute what is new, which is much faster and slightly less accurate.
                       DEFAULT: True on the CPU. The other devices only support False
        options -- the arguments of EventTracker
        """
        if incremental is None:
            incremental = model.getDevice().type == "cpu"

        self.fs = model.fs
        self.reader = IncrementalReader(model) if incremental else WindowReader(model)
        self.tracker = EventTracker(**options)

        self.minStep = max(1, round(updateInterval*model.fs))
        # when the caller is late, the notes must still be found before they leave the window
        self.maxStep = round(model.segmentSizeInSecond*model.fs/8)

        self.pending = []
        self.nPending = 0
        self.nSample = 0

        # the last reading
        self.notes = []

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
        if self.nPending > 0:
            events = self._readPending(final = True)
        else:
            events = self.tracker.update(self.notes, self.nSample/self.fs, final = True)
        return events + self.tracker.close()

    @torch.no_grad()
    def _readPending(self, final = False):
        chunks = torch.cat(self.pending, dim = -1).split(self.maxStep, dim = -1)
        self.pending = []
        self.nPending = 0

        events = []
        for i, chunk in enumerate(chunks):
            self.nSample += chunk.shape[1]
            self.notes = self.reader.read(chunk)
            events += self.tracker.update(self.notes, self.nSample/self.fs, final and i == len(chunks)-1)
        return events
