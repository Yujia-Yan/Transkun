"""
Read the last seconds of music each time there is new sound, for the live mode.

Both readers have the same function:
    read(samples) -- samples with shape [nChannel, nSample], that follow the previous ones
                     returns the notes that are heard, as a list of HeardNote with times in seconds since the
                     beginning
"""
import math
from functools import partial
from types import SimpleNamespace

import torch
import torch.nn as nn
import torch.nn.functional as F

from .CRF import RunningInnerProductDecoder
from .Data import Note
from .LayersTransformer import AttentionMemory
from .Util import makeFrame


class HeardNote(Note):
    """
    A note, and how certain it is, as a difference of score. None when it is not known.

    startCertainty -- how much better the solution is with this note than without it
    endCertainty -- how much better the solution is than the one where this note is not finished
    """
    def __init__(self, start, end, pitch, velocity, hasOnset = True, hasOffset = True,
                 startCertainty = None, endCertainty = None):
        super().__init__(start, end, pitch, velocity, hasOnset, hasOffset)
        self.startCertainty = startCertainty
        self.endCertainty = endCertainty


class WindowReader:
    """
    Read the whole window again each time: the most accurate, but too slow for a CPU.
    """
    def __init__(self, model):
        self.model = model
        self.windowSize = round(model.segmentSizeInSecond*model.fs)
        self.window = None
        self.nSample = 0

    def read(self, samples):
        if self.window is None:
            # it begins with silence
            self.window = torch.zeros(samples.shape[0], self.windowSize)
        self.window = torch.cat([self.window, samples], dim = -1)[:, -self.windowSize:]
        self.nSample += samples.shape[1]

        frames = makeFrame(self.window.to(self.model.getDevice()), self.model.hopSize, self.model.windowSize)
        notes = self.model.transcribeFrames(frames.unsqueeze(0),
                                            lastFrameIdx = round(self.windowSize/self.model.hopSize))[0][0]
        time = (self.nSample-self.windowSize)/self.model.fs
        return [HeardNote(n.start+time, n.end+time, n.pitch, n.velocity, n.hasOnset, n.hasOffset) for n in notes]


class IncrementalReader:
    """
    Only compute what is new, on the CPU.

    The network sees the music as time slots of 8 frames, and it only works well when all the slots of a window
    are there. Here the window does not move with the music: the slots are filled one after the other, and the
    ones that are still empty contain silence. For the slots that are not computed, the attention along the time
    uses the keys and the values that have been kept.

    When the window is full, another one begins with the last seconds of music. It is prepared a little before, one
    layer of the network at a time, so that no update takes much longer than the others.
    """
    framesPerSlot = 8

    # what a slot depends on in the convolutions that come before the transformer, in slots
    convContext = 3

    def __init__(self, model, nSlot = 10, nContextSlot = 44, nPreparedAgain = 3, historyInSecond = 3):
        """
        nSlot -- how many of the last slots are computed again each time
        nContextSlot -- how many slots are kept when another window begins
        nPreparedAgain -- how many of the slots that have been prepared are computed again when it begins, because
                          they did not know what follows them
        historyInSecond -- how far the notes are returned
        """
        self.model = model
        self.backbone = model.backbone
        if not (model.useInnerProductScorer and model.scorer.lengthScaling == "linear" and self.backbone.upsampleProjOnly):
            raise NotImplementedError("this configuration of the model can not be read incrementally")
        if model.getDevice().type != "cpu":
            raise NotImplementedError("incremental reading only works on the CPU, use incremental = False")

        self.hop = model.hopSize
        self.nSlot = nSlot
        self.nContextSlot = nContextSlot
        self.nPreparedAgain = nPreparedAgain
        self.history = round(historyInSecond*model.fs/self.hop)
        self.outputIndices = torch.tensor(model.targetMIDIPitch)

        self.windowSize = round(model.segmentSizeInSecond*model.fs)
        self.nFrame = math.ceil(self.windowSize/self.hop)+1
        # the convolutions add 7 frames, see Backbone
        self.nSlotTotal = math.ceil((self.nFrame+7)/self.framesPerSlot)

        self.sound = None
        self.soundBegin = 0
        self.nSample = 0

        self.silence, self.normStats = self._computeSilence()
        self.window = self._newWindow(0)

        # the next window, and what remains to be computed for it
        self.nextWindow = None
        self.preparation = iter(())

    @torch.no_grad()
    def read(self, samples):
        self.sound = samples if self.sound is None else torch.cat([self.sound, samples], dim = -1)
        self.nSample += samples.shape[1]

        if self._lastFrame(self.window) >= self.nFrame:
            self._changeWindow()
        self._forgetOldSound()

        window = self.window
        last = self._lastFrame(window)
        # the next slot already hears a part of the present
        endSlot = min(last//self.framesPerSlot+2, self.nSlotTotal)
        for _ in self._compute(window, window.nextSlot, endSlot, last+1):
            pass
        window.nextSlot = max(0, endSlot-self.nSlot)

        self._prepareNextWindow(samples.shape[1])

        path = window.decoder.decode(since = max(0, last-self.history))
        notes = self.model.describeIntervals(window.ctx[:, :last+1].unsqueeze(0), path, lastFrameIdx = last)[0][0]
        return self._addCertainty(notes, path, window)

    def _addCertainty(self, notes, path, window):
        """ notes -- what describeIntervals returns for path, with times that are relative to the window """
        tracks = {pitch: [] for pitch in self.model.targetMIDIPitch}
        for n in notes:
            # sorted by time, as the intervals
            tracks[n.pitch].append(n)

        time = window.begin/self.model.fs
        result = []
        for track, scores, endCertainty in zip(tracks.values(), window.decoder.scoresOf(path),
                                               window.decoder.certaintyOfEnds(path)):
            for n, score in zip(track, scores):
                # when the music has begun before the window, nothing really starts with it
                hasOnset = n.hasOnset and (window.begin == 0 or n.start > 2*self.hop/self.model.fs)
                # there is no doubt when the same pitch has been played again since
                end = endCertainty if n is track[-1] else math.inf
                result.append(HeardNote(n.start+time, n.end+time, n.pitch, n.velocity, hasOnset, n.hasOffset, score, end))
        return result

    def _lastFrame(self, window):
        return (self.nSample-window.begin)//self.hop

    def _newWindow(self, begin):
        """ begin -- the first sample of the window """
        size = self.model.scorer.size
        nTrack = len(self.outputIndices)
        return SimpleNamespace(begin = begin,
                               memories = {layer: memory.copy() for layer, memory in self.silence.items()},
                               ctx = torch.zeros(nTrack, self.nFrame, size),
                               decoder = RunningInnerProductDecoder(nTrack, self.nFrame, size*self.model.scorer.expansionFactor),
                               # the first slot that has to be computed
                               nextSlot = 0)

    def _prepareNextWindow(self, step):
        """
        step -- the number of new samples of this update, the next ones are probably similar
        """
        if self.nextWindow is not None:
            next(self.preparation, None)
            return

        # see _compute. The updates take longer during the preparation, about 1.5 times
        nUpdate = len(self.backbone.encoderLayers)+2
        remaining = self.nFrame-self._lastFrame(self.window)
        if remaining*self.hop > 1.5*(nUpdate+1)*step:
            return

        self.nextWindow = self._newWindow(self.window.begin+(self.nFrame-self.nContextSlot*self.framesPerSlot)*self.hop)

        # only the slots for which all the sound is known
        nReady = max(0, self._lastFrame(self.nextWindow)//self.framesPerSlot-1)
        if nReady > 0:
            self.nextWindow.nextSlot = max(0, nReady-self.nPreparedAgain)
            self.preparation = self._compute(self.nextWindow, 0, nReady, nReady*self.framesPerSlot)

    def _changeWindow(self):
        if self.nextWindow is not None:
            # what has not been done in time
            for _ in self.preparation:
                pass
            self.window = self.nextWindow
        self.nextWindow = None
        self.preparation = iter(())

        last = self._lastFrame(self.window)
        if last >= self.nFrame:
            # there was too much new sound to prepare anything
            self.window = self._newWindow(self.window.begin+(last-self.nContextSlot*self.framesPerSlot)*self.hop)

    def _compute(self, window, firstSlot, endSlot, endFrame):
        """
        Compute some slots of a window, whose results are used up to endFrame. This is a generator that has to be
        consumed. It stops after the convolutions and after each layer.
        """
        sound = self.sound[:, max(0, window.begin-self.soundBegin):]
        features = self._embed(sound, firstSlot, endSlot, *self._level())
        yield

        for h in self._encode(features, firstSlot, window.memories):
            yield

        firstFrame = firstSlot*self.framesPerSlot
        ctx = h[:, :endFrame-firstFrame]
        window.ctx[:, firstFrame:endFrame] = ctx
        q, k, diag = self.model.scorer.project(ctx)
        window.decoder.update(firstFrame, q, k, diag.squeeze(-1))

    def _forgetOldSound(self):
        """ the present window is needed, and the last seconds for the level """
        excess = min(self.window.begin, self.nSample-self.windowSize)-self.soundBegin
        if excess > self.windowSize//4:
            self.sound = self.sound[:, excess:].clone()
            self.soundBegin += excess

    def _level(self):
        """
        The average and the deviation of the last seconds. The silence before the beginning does not count: the
        level has to be steady, otherwise the new slots do not have the same loudness as the ones that are kept.
        """
        recent = self.sound[:, -self.windowSize:].double()
        # the very first moments do not tell the level
        n = recent.shape[0]*max(recent.shape[1], self.model.fs)
        mean = recent.sum()/n
        return float(mean), math.sqrt(max(0, float(recent.square().sum()/n-mean**2)))

    def _embed(self, sound, firstSlot, endSlot, mean, std):
        """
        What the transformer receives for some slots.

        sound -- from the beginning of the window
        """
        firstComputed = max(0, firstSlot-self.convContext)
        firstFrame = firstComputed*self.framesPerSlot-4
        # silence follows the present, up to the end of the window
        endFrame = min(self.nFrame, (endSlot+self.convContext-1)*self.framesPerSlot)

        # one more frame on each side for the first convolution
        begin, end = max(0, firstFrame-1), min(self.nFrame, endFrame+1)
        x = self._frames((sound-mean)/(std+1e-8), begin, end)
        x = self.model.framewiseFeatureExtractor(x.unsqueeze(0)).contiguous()
        x = x.view(1, *x.shape[-3:]).permute(0, 3, 1, 2)

        posEmbed = self.backbone.posEmbedBuilder(torch.arange(x.shape[-1]).float())
        h = self.backbone.inputConv(x)+posEmbed.transpose(-1, -2).unsqueeze(-2)
        h = h[:, :, max(0, firstFrame)-begin:endFrame-begin]

        # Backbone adds 4 empty frames before the window and 3 after it
        h = F.pad(h, (2, 1, max(0, -firstFrame), 3 if endFrame == self.nFrame else 0))
        h = normalizedWith(self.normStats, self.backbone.downConv[1:], h)

        return h.permute(0, 2, 3, 1)[:, firstSlot-firstComputed:endSlot-firstComputed]

    def _frames(self, sound, begin, end):
        """ the same frames as makeFrame, from begin to end, with silence after the sound """
        size = self.model.windowSize
        first = begin*self.hop-size//2
        last = (end-1)*self.hop-size//2+size

        x = sound[:, max(0, first):max(0, last)]
        x = F.pad(x, (max(0, -first), last-max(0, first)-x.shape[1]))
        return x.unfold(-1, size, self.hop)

    def _encode(self, features, firstSlot, memories):
        """
        Same as Backbone.encode, as a generator that stops after each layer. The last value is the output for the
        frames of these slots, with shape [P, T, D].
        """
        # position 0 is the aggregation track
        slots = torch.cat([torch.zeros(1, dtype = torch.long),
                           torch.arange(firstSlot, firstSlot+features.shape[1])+1])

        h = self.backbone.beforeLayers(features, self.outputIndices, lambda builder, *coords: builder(*coords), slots)
        for layer in self.backbone.encoderLayers:
            h = layer(h, rememberT = partial(memories[layer].update, slots))
            yield h

        yield self.backbone.afterLayers(h, len(self.outputIndices))[0]

    @torch.no_grad()
    def _computeSilence(self):
        """
        returns the attention memories of a window with a few seconds of music followed by silence,
        and the statistics of the normalization layers for it
        """
        self.normStats = []
        sound = exampleSound(self.model.fs, self.nContextSlot*self.framesPerSlot*self.hop)
        padded = F.pad(sound, (0, self.windowSize-sound.shape[1]))

        memories = {layer: AttentionMemory(self.nSlotTotal+1) for layer in self.backbone.encoderLayers}
        features = self._embed(sound, 0, self.nSlotTotal, float(padded.mean()), float(padded.std()))
        for _ in self._encode(features, 0, memories):
            pass
        return memories, self.normStats


def normalizedWith(stats, layers, h):
    """
    Call the layers with constant statistics for the group normalization, so that the result for a part of the
    sequence does not depend on the rest.

    stats -- the mean and the variance of each group, for each normalization layer. They are added when it is empty
    """
    measure = len(stats) == 0
    idx = 0
    for layer in layers:
        if not isinstance(layer, nn.GroupNorm):
            h = layer(h)
            continue

        if measure:
            groups = h.reshape(h.shape[0], layer.num_groups, -1)
            stats.append((groups.mean(-1), groups.var(-1, unbiased = False)))

        mean, var = [_.repeat_interleave(h.shape[1]//layer.num_groups, dim = -1)[..., None, None] for _ in stats[idx]]
        h = (h-mean)*torch.rsqrt(var+layer.eps)*layer.weight[:, None, None]+layer.bias[:, None, None]
        idx += 1
    return h


def exampleSound(fs, nSample):
    """ a few chords that fade out, roughly like the ones of a piano, with shape [1, nSample] """
    t = torch.arange(nSample)/fs
    sound = torch.zeros(nSample)
    chords = [(48, 60, 64, 67), (43, 59, 62, 67), (45, 57, 60, 64), (41, 57, 60, 65)]
    for i in range(math.ceil(nSample/fs/0.5)):
        elapsed = (t-i*0.5).clamp(min = 0)
        for pitch in chords[i%len(chords)]:
            f0 = 440*2**((pitch-69)/12)
            for harmonic in range(1, 9):
                sound += torch.sin(2*math.pi*f0*harmonic*elapsed)*torch.exp(-elapsed*(2+harmonic))/harmonic**1.5
    return (sound/sound.abs().max()*0.5).unsqueeze(0)
