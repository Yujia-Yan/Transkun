"""
Read the last seconds of music each time there is new sound, for the live mode.

Both readers have the same function:
    read(samples) -- samples with shape [nChannel, nSample], that follow the previous ones
                     returns the notes that are heard, with times in seconds since the beginning
"""
import math
from functools import partial

import torch
import torch.nn as nn
import torch.nn.functional as F

from .CRF import RunningInnerProductDecoder
from .LayersTransformer import AttentionMemory
from .Util import makeFrame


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
        return moveNotes(notes, (self.nSample-self.windowSize)/self.model.fs)


class IncrementalReader:
    """
    Only compute what is new, on the CPU.

    The network sees the music as time slots of 8 frames, and it only works well when all the slots of a window
    are there. Here the window does not move with the music: the slots are filled one after the other, and the
    ones that are still empty contain silence. For the slots that are not computed, the attention along the time
    uses the keys and the values that have been kept.

    When the window is full, another one begins with the last seconds of music.
    """
    framesPerSlot = 8

    # what a slot depends on in the convolutions that come before the transformer, in slots
    convContext = 3

    def __init__(self, model, nSlot = 10, nContextSlot = 22, historyInSecond = 3):
        """
        nSlot -- how many of the last slots are computed again each time
        nContextSlot -- how many slots are kept when another window begins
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
        self._startWindow(0)

    @torch.no_grad()
    def read(self, samples):
        self.sound = samples if self.sound is None else torch.cat([self.sound, samples], dim = -1)
        self.nSample += samples.shape[1]

        last = (self.nSample-self.begin)//self.hop
        if last >= self.nFrame:
            context = self.nContextSlot*self.framesPerSlot
            self._startWindow(self.begin+(last-context)*self.hop)
            last = context

        self._forgetOldSound()

        # the next slot already hears a part of the present
        endSlot = min(last//self.framesPerSlot+2, self.nSlotTotal)
        firstSlot = max(0, self.nSlotDone-self.nSlot)
        self.nSlotDone = endSlot
        firstFrame = firstSlot*self.framesPerSlot

        features = self._embed(self.sound[:, max(0, self.begin-self.soundBegin):], firstSlot, endSlot, *self._level())
        ctx = self._encode(features, firstSlot, self.memories)[:, :last+1-firstFrame]

        self.ctx[:, firstFrame:last+1] = ctx
        q, k, diag = self.model.scorer.project(ctx)
        self.decoder.update(firstFrame, q, k, diag.squeeze(-1))

        path = self.decoder.decode(since = max(0, last-self.history))
        notes = self.model.describeIntervals(self.ctx[:, :last+1].unsqueeze(0), path, lastFrameIdx = last)[0][0]

        if self.begin > 0:
            # the music has begun before the window, so nothing really starts with it
            for n in notes:
                n.hasOnset = n.hasOnset and n.start > 2*self.hop/self.model.fs

        return moveNotes(notes, self.begin/self.model.fs)

    def _startWindow(self, begin):
        """ begin -- the first sample of the window """
        self.begin = begin
        self.nSlotDone = 0
        self.memories = {layer: memory.copy() for layer, memory in self.silence.items()}

        size = self.model.scorer.size*self.model.scorer.expansionFactor
        nTrack = len(self.outputIndices)
        self.ctx = torch.zeros(nTrack, self.nFrame, self.model.scorer.size)
        self.decoder = RunningInnerProductDecoder(nTrack, self.nFrame, size)

    def _forgetOldSound(self):
        """ the present window is needed, and the last seconds for the level """
        excess = min(self.begin, self.nSample-self.windowSize)-self.soundBegin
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
        """ returns the output for the frames of these slots, with shape [P, T, D] """
        # position 0 is the aggregation track
        slots = torch.cat([torch.zeros(1, dtype = torch.long),
                           torch.arange(firstSlot, firstSlot+features.shape[1])+1])

        return self.backbone.encode(
                features, self.outputIndices,
                posEmbedding = lambda builder, *coords: builder(*coords),
                runLayer = lambda layer, h: layer(h, rememberT = partial(memories[layer].update, slots)),
                slots = slots)[0]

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
        self._encode(features, 0, memories)
        return memories, self.normStats


def moveNotes(notes, time):
    for n in notes:
        n.start += time
        n.end += time
    return notes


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
