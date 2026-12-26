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
    assert torch.allclose(reader._encode(features, 0, memories)[:, :691], expected, atol=1e-3)

    # only a part of the slots
    for first, end in ((0, 2), (1, 9), (2, 5), (40, 47), (80, 88), (86, 88)):
        part = reader._embed(sound, first, end, *level)
        assert torch.allclose(part, features[:, first:end], atol=1e-4), (first, end)
        result = reader._encode(part, first, memories)[:, :691-8*first]
        assert torch.allclose(result, expected[:, 8*first:8*end], atol=1e-3), (first, end)


@pytest.mark.parametrize("step", [0.11, 0.2, 1.7])
def test_blocks_give_the_same_notes_as_everything_at_once(model, step):
    sound = noise(9)
    # here all the slots are computed again each time
    blocks = freeze(IncrementalReader(model, nSlot=88))
    for part in sound.split(round(step*FS), dim=-1):
        notes = blocks.read(part)
    expected = describe(freeze(IncrementalReader(model)).read(sound))
    assert len(expected) > 20
    assert describe(notes) == expected


def test_next_window_continues_the_music(model):
    sound = noise(24)
    reader = freeze(IncrementalReader(model, nSlot=88, nContextSlot=22))
    begins = []
    for part in sound.split(round(0.2*FS), dim=-1):
        notes = reader.read(part)
        begins.append(reader.begin)
        assert reader.nSample-reader.begin <= 16*FS
        # nothing is kept for ever
        assert reader.sound.shape[1] <= 21*FS

    # one change, that keeps 4 s of music and the same frames
    assert len(set(begins)) == 2 and begins[-1] % HOP == 0
    change = [i for i in range(1, len(begins)) if begins[i] != begins[i-1]][0]
    assert (change+1)*0.2 - begins[-1]/FS == pytest.approx(22*8*HOP/FS, abs=2*HOP/FS)

    # the same as if the music began there
    alone = freeze(IncrementalReader(model)).read(sound[:, begins[-1]:])
    assert len(alone) == len(notes) > 20
    for a, b in zip(alone, notes):
        assert (a.pitch, a.velocity) == (b.pitch, b.velocity)
        assert [a.start+begins[-1]/FS, a.end+begins[-1]/FS] == pytest.approx([b.start, b.end], abs=1e-4)


def test_every_frame_at_the_end_of_a_window(model):
    sound = noise(17)
    reader = freeze(IncrementalReader(model))
    reader.read(sound[:, :680*HOP])
    lasts = []
    for i in range(680, 710):
        notes = reader.read(sound[:, i*HOP:(i+1)*HOP])
        lasts.append((reader.nSample-reader.begin)//HOP)
        assert reader.decoder.T == lasts[-1]+1
        assert max(n.end for n in notes) <= (i+1)*HOP/FS+0.02
    # up to the last frame of the window, then the next window
    assert lasts == [*range(681, 691), *range(176, 196)]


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
    later.sound, later.nSample = sound[:, :0], 0
    later._startWindow(100*HOP)
    later.soundBegin = later.nSample = 100*HOP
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
