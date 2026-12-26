"""
The fast reader of the live mode only computes a part of the network: it must give the same numbers as the model.
"""
import math

import pytest
import torch
import torch.nn.functional as F

from transkun.LayersTransformer import AttentionMemory
from transkun.Live import LiveTranscriber
from transkun.LiveReader import IncrementalReader, WindowReader, exampleSound
from transkun.ModelTransformer import ModelConfig, TransKun
from transkun.Util import makeFrame

FS = 44100
HOP = 1024


@pytest.fixture(scope="module")
def model():
    torch.manual_seed(0)
    conf = ModelConfig()
    conf.baseSize, conf.nHead, conf.nLayers, conf.nExtraWins = 8, 2, 2, 1
    model = TransKun(conf).eval()
    # a model that is not trained would not find any event
    model.scorer.map[0].weight.data *= 20
    with torch.no_grad():
        yield model


def noise(seconds, nChannel=2, seed=0):
    """ its loudness changes all the time """
    gen = torch.Generator().manual_seed(seed)
    n = round(seconds*FS)
    return torch.randn(nChannel, n, generator=gen)*(1.1+torch.sin(torch.arange(n)/FS*5))*0.1


def describe(notes):
    return [(n.pitch, round(n.start, 3), round(n.end, 3), n.velocity, bool(n.hasOnset), bool(n.hasOffset)) for n in notes]


def last(generator):
    for value in generator:
        pass
    return value


def freeze(reader, level=(0.0, 0.1)):
    """ the level depends on the sound that has been heard before, which is not the subject of these tests """
    reader._level = lambda: level
    return reader


def test_frames_are_the_ones_of_the_model(model):
    reader = IncrementalReader(model)
    sound = noise(16)
    frames = makeFrame(sound, HOP, 4096)
    assert torch.equal(reader._frames(sound, 0, 691), frames)
    assert torch.equal(reader._frames(sound, 100, 117), frames[:, 100:117])
    # silence after the sound
    assert torch.equal(reader._frames(sound[:, :5*FS], 200, 260), makeFrame(F.pad(sound[:, :5*FS], (0, 11*FS)), HOP, 4096)[:, 200:260])


def test_same_output_as_the_model(model):
    reader = IncrementalReader(model)
    assert (reader.nFrame, reader.nSlotTotal) == (691, 88)

    sound = noise(16)
    frames = makeFrame(sound, HOP, 4096)
    expected = model.computeContext(frames.unsqueeze(0))[0]

    # without the constants that are used for the live mode
    reader.normStats = []
    level = float(frames.mean()), float(frames.std())
    features = reader._embed(sound, 0, 88, *level)
    memories = {layer: AttentionMemory(89) for layer in model.backbone.encoderLayers}
    assert torch.allclose(last(reader._encode(features, 0, memories))[:, :691], expected, atol=1e-3)

    # only a part of the slots
    for first, end in ((0, 2), (1, 9), (2, 5), (40, 47), (80, 88), (86, 88)):
        part = reader._embed(sound, first, end, *level)
        assert torch.allclose(part, features[:, first:end], atol=1e-4), (first, end)
        result = last(reader._encode(part, first, memories))[:, :691-8*first]
        assert torch.allclose(result, expected[:, 8*first:8*end], atol=1e-3), (first, end)


@pytest.mark.parametrize("step", [0.11, 0.2, 1.7])
def test_blocks_give_the_same_notes_as_everything_at_once(model, step):
    sound = noise(9)
    # here all the slots are computed again each time
    blocks = freeze(IncrementalReader(model, nSlot=88))
    for part in sound.split(round(step*FS), dim=-1):
        notes = blocks.read(part)
    once = freeze(IncrementalReader(model)).read(sound)
    expected = describe(once)
    assert len(expected) > 20
    assert describe(notes) == expected
    for a, b in zip(notes, once):
        assert (a.startCertainty, a.endCertainty) == pytest.approx((b.startCertainty, b.endCertainty), abs=0.05)


def test_certainty_of_each_note(model):
    reader = freeze(IncrementalReader(model, historyInSecond=30))
    notes = reader.read(noise(9))
    decoder = reader.window.decoder
    paths = dict(zip(model.targetMIDIPitch, decoder.decode()))
    for pitch, path in paths.items():
        track = [n for n in notes if n.pitch == pitch]
        # the same intervals, up to the half frame of the refined times
        assert [(n.start, n.end) for n in track] == [pytest.approx((b*HOP/FS, e*HOP/FS), abs=HOP/FS) for b, e in path]
        for n, (begin, end) in zip(track, path):
            if end > begin:
                index = model.targetMIDIPitch.index(pitch)
                score = float(decoder.q[index, end]@decoder.k[index, begin])*(end-begin)
                assert n.startCertainty == pytest.approx(score, abs=1e-3)
        assert [n.endCertainty for n in track[:-1]] == [math.inf]*len(track[:-1])
        assert all(math.isfinite(n.endCertainty) for n in track[-1:])


def test_certainty_is_not_known_with_the_whole_window(model):
    notes = WindowReader(model).read(noise(2))
    assert notes and all(n.startCertainty is None and n.endCertainty is None for n in notes)


@pytest.mark.parametrize("step, nContextSlot", [(0.2, 44), (0.2, 22), (1.9, 44)])
def test_next_window_continues_the_music(model, step, nContextSlot):
    sound = noise(20)
    # what has been prepared is computed again, to compare it with a window that has not been prepared
    reader = freeze(IncrementalReader(model, nSlot=88, nContextSlot=nContextSlot, nPreparedAgain=88))
    begins = []
    for part in sound.split(round(step*FS), dim=-1):
        notes = reader.read(part)
        begins.append(reader.window.begin)
        assert reader.nSample-begins[-1] <= 691*HOP
        # nothing is kept for ever
        assert reader.sound.shape[1] <= 22*FS

    # one change, that keeps some seconds of music and the same frames
    assert set(begins) == {0, (691-8*nContextSlot)*HOP}

    # the same as if the music began there. The notes of an untrained model depend on the smallest differences,
    # so it is the output of the network that is compared
    alone = freeze(IncrementalReader(model, nContextSlot=nContextSlot))
    shifted = alone.read(sound[:, begins[-1]:])
    assert alone.window.decoder.T == reader.window.decoder.T
    assert alone.window.ctx.abs().max() > 0.05
    assert torch.allclose(alone.window.ctx, reader.window.ctx, atol=1e-5)
    assert max(n.end for n in notes) == pytest.approx(max(n.end for n in shifted)+begins[-1]/FS, abs=1e-3)


def test_window_is_prepared_one_layer_at_a_time(model):
    sound = noise(18)
    reader = freeze(IncrementalReader(model))
    computed = []       # the slots of each call of a layer
    layer = model.backbone.encoderLayers[0]
    forward = layer.forward
    layer.forward = lambda h, **k: computed.append(h.shape[1]-1) or forward(h, **k)
    try:
        for part in sound.split(round(0.2*FS), dim=-1):
            computed.append(0)
            window, prepared = reader.window, reader.nextWindow
            reader.read(part)
            if reader.window is not window and window.begin == 0:
                # it is the window that has been prepared, and little remained to be done
                assert reader.window is prepared
                change = len(computed)
                assert 5 < computed[-1] < 20
    finally:
        layer.forward = forward
    # the largest computation takes place before the change, for the slots whose sound is known
    assert 30 < max(computed[1:change-1]) <= 44
    assert reader.nextWindow is None


def test_prepared_window_gives_almost_the_same_output(model):
    sound = noise(17)
    outputs = []
    for nPreparedAgain in (3, 88):
        reader = freeze(IncrementalReader(model, nPreparedAgain=nPreparedAgain))
        for part in sound.split(round(0.2*FS), dim=-1):
            reader.read(part)
        assert reader.window.begin > 0
        outputs.append(reader.window.ctx[:, :reader.window.decoder.T])
    difference = (outputs[0]-outputs[1]).abs()
    # the prepared slots did not know the last second, but they are not empty
    assert 0 < difference.max() < outputs[1].abs().max()/2


def test_window_can_not_be_prepared_when_updates_are_rare(model):
    # 9 s of sound at once
    sound = noise(27)
    reader = freeze(IncrementalReader(model))
    for part in sound.split(9*FS, dim=-1):
        notes = reader.read(part)
        assert reader._lastFrame(reader.window) < 691
    assert max(n.end for n in notes) == pytest.approx(27, abs=0.05)


def test_every_frame_at_the_end_of_a_window(model):
    sound = noise(17)
    reader = freeze(IncrementalReader(model))
    reader.read(sound[:, :670*HOP])
    lasts = []
    for i in range(670, 710):
        notes = reader.read(sound[:, i*HOP:(i+1)*HOP])
        lasts.append(reader._lastFrame(reader.window))
        assert reader.window.decoder.T == lasts[-1]+1
        assert max(n.end for n in notes) <= (i+1)*HOP/FS+0.02
    # up to the last frame of the window, then the next window
    assert lasts == [*range(671, 691), *range(352, 372)]


@pytest.mark.parametrize("seed", range(3))
def test_updates_of_any_duration(model, seed):
    gen = torch.Generator().manual_seed(seed)
    sound = noise(40, nChannel=1)
    live = LiveTranscriber(model, updateInterval=0)
    begin, held, previous = 0, set(), {}
    events = []
    while begin < sound.shape[1]:
        n = int(torch.randint(1, 3*FS if seed == 0 else FS, (1,), generator=gen))
        events += live.feed(sound[0, begin:begin+n])
        begin += n
    for e in events+live.stop():
        assert 0 <= e.time <= 40.1
        assert e.type.endswith("On") != (e.pitch in held)
        (held.add if e.type.endswith("On") else held.remove)(e.pitch)
    assert not held and len(events) > 50


def test_nothing_starts_with_a_window_that_is_not_the_first_one(model):
    sound = noise(14)
    first = freeze(IncrementalReader(model, historyInSecond=30))
    assert any(n.hasOnset and n.start < 0.04 for n in first.read(sound[:, :5*FS]))

    later = freeze(IncrementalReader(model, historyInSecond=30))
    later.window.begin = later.soundBegin = later.nSample = 100*HOP
    notes = later.read(sound[:, :5*FS])
    begin = 100*HOP/FS
    assert any(n.start-begin < 0.04 for n in notes)
    assert not any(n.hasOnset for n in notes if n.start-begin <= 2*HOP/FS)


def test_level_is_steady(model):
    reader = IncrementalReader(model)
    sound = 0.2*torch.sin(torch.arange(30*FS)*0.05).unsqueeze(0)+0.01
    levels = []
    for part in sound.split(FS//2, dim=-1):
        reader.sound = part if reader.sound is None else torch.cat([reader.sound, part], dim=-1)
        levels.append(reader._level())
    # after the first second, whatever the silence before the beginning
    for mean, std in levels[2:]:
        assert mean == pytest.approx(0.01, abs=1e-3)
        assert std == pytest.approx(0.2/math.sqrt(2), rel=0.01)
    assert levels[0][1] < levels[2][1]


def test_silence_is_accepted(model):
    for reader in (IncrementalReader(model), WindowReader(model)):
        for part in torch.zeros(1, 2*FS).split(FS//2, dim=-1):
            assert all(math.isfinite(n.start) for n in reader.read(part))


def test_readers_agree_on_the_time(model):
    # the same sound for both, one uses its last 16 s and the other one begins with it
    sound = noise(3)
    for reader in (IncrementalReader(model), WindowReader(model)):
        for part in sound.split(FS, dim=-1):
            notes = reader.read(part)
        assert reader.nSample == 3*FS
        assert notes and max(n.end for n in notes) == pytest.approx(3, abs=0.05)


def test_fast_reader_is_used_on_the_cpu(model):
    assert isinstance(LiveTranscriber(model).reader, IncrementalReader)
    assert isinstance(LiveTranscriber(model, incremental=False).reader, WindowReader)


def test_other_configurations_are_refused(model, monkeypatch):
    monkeypatch.setattr(model.scorer, "lengthScaling", "sqrt")
    with pytest.raises(NotImplementedError):
        IncrementalReader(model)


def test_only_on_the_cpu(model, monkeypatch):
    monkeypatch.setattr(model, "getDevice", lambda: torch.device("cuda"))
    with pytest.raises(NotImplementedError, match="incremental = False"):
        IncrementalReader(model)
    # the default is the one that works
    assert isinstance(LiveTranscriber(model).reader, WindowReader)


def test_example_sound():
    sound = exampleSound(FS, 4*FS)
    assert sound.shape == (1, 4*FS)
    assert sound.abs().max() == pytest.approx(0.5)
    # always the same, as the results depend on it
    assert torch.equal(sound, exampleSound(FS, 4*FS))
