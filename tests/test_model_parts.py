"""
Parts of the model that do not need audio.
"""
import json
import math
import warnings
from functools import partial
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

import transkun
from transkun.Data import Note
from transkun.LayersTransformer import AttentionMemory, Backbone, MultiHeadAttentionKernel
from transkun.ModelTransformer import ModelConfig, TransKun
from transkun.Util import MelSpectrum, melFilterBank

PRETRAINED = Path(transkun.__file__).parent/"pretrained"/"2.0.pt"


def test_mel_filters_match_the_checkpoint():
    stored = torch.load(PRETRAINED, map_location="cpu")["state_dict"]["framewiseFeatureExtractor.freq2mels"]
    computed = melFilterBank(2049, 30, 8000, 229, 44100)
    assert computed.shape == stored.shape
    # the filters go up to 1
    assert (computed-stored).abs().max() < 1e-4


def smallBackbone(useGradientCheckpoint):
    torch.manual_seed(0)
    return Backbone(inputSize=2, baseSize=8, posEmbedInitGamma=1, nHead=2, nLayers=2,
                    useGradientCheckpoint=useGradientCheckpoint)


def run(model, x):
    return model(x, outputIndices=torch.tensor([-64, 60, 61]))


def test_gradient_checkpoint_does_not_change_the_gradients():
    x = torch.randn(2, 20, 32, 2)
    gradients = []
    for useGradientCheckpoint in (True, False):
        model = smallBackbone(useGradientCheckpoint)
        model.train(useGradientCheckpoint)
        run(model, x).square().sum().backward()
        gradients.append({name: p.grad for name, p in model.named_parameters()})

    assert gradients[0].keys() == gradients[1].keys()
    for name in gradients[0]:
        assert gradients[0][name] is not None, name
        assert torch.allclose(gradients[0][name], gradients[1][name], rtol=1e-4, atol=1e-6), name


@pytest.mark.parametrize("training", [True, False])
def test_no_warning_and_no_gradient_checkpoint_without_gradients(training, monkeypatch):
    def unexpected(*args, **kwargs):
        raise AssertionError("gradient checkpointing is useless here")

    model = smallBackbone(True).train(training)
    monkeypatch.setattr(torch.utils.checkpoint, "checkpoint", unexpected)
    with torch.no_grad(), warnings.catch_warnings():
        warnings.simplefilter("error")
        assert run(model, torch.randn(1, 20, 32, 2)).shape == (1, 3, 20, 8)


@pytest.mark.parametrize("toMono, log", [(True, True), (False, False)])
def test_mel_spectrum_is_the_one_of_all_the_frequencies(toMono, log):
    torch.manual_seed(0)
    module = MelSpectrum(1024, 30, 8000, 60, 44100, nExtraWins=2, log=log, toMono=toMono)
    frames = torch.randn(2, 2, 5, 1024)

    # the definition, without leaving any frequency out
    power = module.spectrogramExtractor(frames).abs().pow(2)
    if toMono:
        power = power.mean(dim=-4, keepdim=True)
    expected = (power.transpose(-1, -2)@module.freq2mels).transpose(-1, -2)
    if log:
        expected = ((expected+module.eps).log()-math.log(module.eps))/(-math.log(module.eps))

    result = module(frames)
    assert result.shape == expected.shape
    assert torch.allclose(result, expected, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("queryShape, keyShape", [((2, 7, 11, 16), (2, 7, 11, 16)),
                                                  ((2, 1, 11, 16), (2, 1, 40, 16)),    # one track that reads all others
                                                  ((2, 7, 11, 16), (2, 1, 11, 16)),    # all tracks read the same one
                                                  ((3, 11, 16), (3, 11, 16))])
def test_attention_matches_its_definition(queryShape, keyShape):
    torch.manual_seed(0)
    module = MultiHeadAttentionKernel(16, 4, kernel=None)
    query, key = torch.randn(queryShape), torch.randn(keyShape)

    q, k, v = [(x@w).unflatten(-1, (4, 4)).transpose(-2, -3) for x, w in
               ((query, module.q_proj_weight), (key, module.k_proj_weight), (key, module.v_proj_weight))]
    weights = F.softmax(q@k.transpose(-1, -2)/2, dim=-1)
    expected = module.out_proj((weights@v).transpose(-2, -3).flatten(-2, -1))

    result = module(query, key)
    assert result.shape == query.shape
    assert torch.allclose(result, expected, atol=1e-5)


@torch.no_grad()
def test_position_embeddings_can_be_kept_between_calls():
    model = smallBackbone(True).eval()
    cache = {}
    for nT in (20, 20, 36):
        x = torch.randn(1, nT, 32, 2)
        indices = torch.tensor([-64, 60, 61])
        assert torch.equal(model(x, indices, posEmbedCache=cache), model(x, indices))
    # for the frequencies of the input, then for the positions at the two lengths
    assert len(cache) == 5


@torch.no_grad()
def test_a_part_of_the_time_can_be_computed_again():
    model = smallBackbone(True).eval()
    indices = torch.tensor([-64, 60, 61])
    x = torch.randn(1, 11, 5, 32)      # 11 slots, after the convolutions
    simple = lambda builder, *coords: builder(*coords)
    whole = model.encode(x, indices, simple, lambda layer, h: layer(h))
    assert whole.shape == (1, 3, 88, 8)

    memories = {layer: AttentionMemory(12) for layer in model.encoderLayers}

    def encodePart(x, begin):
        # the aggregation track is always computed
        slots = torch.tensor([0, *range(begin+1, begin+1+x.shape[1])])
        return model.encode(x, indices, simple,
                            lambda layer, h: layer(h, rememberT=partial(memories[layer].update, slots)), slots)

    # wrong values for the last slots, then the right ones
    changed = x.clone()
    changed[:, 7:] += 1
    assert not torch.allclose(encodePart(changed, 0), whole, atol=1e-3)
    encodePart(x[:, 7:], 7)
    copies = {layer: memory.copy() for layer, memory in memories.items()}

    # the slots before were computed with the wrong ones, they need to be computed again
    encodePart(x, 0)
    assert torch.allclose(encodePart(x[:, 7:], 7), whole[:, :, 56:], atol=1e-5)
    assert torch.allclose(encodePart(x[:, 2:5], 2), whole[:, :, 16:40], atol=1e-5)

    # a copy does not change with the original
    assert any(not torch.equal(copies[layer].k, memories[layer].k) for layer in memories)


def smallModel():
    torch.manual_seed(0)
    conf = ModelConfig()
    conf.baseSize, conf.nHead, conf.nLayers, conf.nExtraWins = 8, 2, 1, 1
    return TransKun(conf).eval()


@torch.no_grad()
def test_position_embeddings_are_not_kept_after_transcribe():
    model = smallModel()
    audio = torch.randn(44100, 2)
    contexts = []
    computeContext = model.computeContext
    model.computeContext = lambda *args: contexts.append(computeContext(*args)) or contexts[-1]

    model.transcribe(audio)
    for p in model.backbone.posEmbedBuilderAttnTF.parameters():
        p.mul_(2)
    model.transcribe(audio)
    n = len(contexts)//2
    assert not torch.allclose(contexts[0], contexts[n])


@pytest.mark.parametrize("duration, nSegment", [(0, 1), (0.5, 2), (8, 2), (8.1, 3), (16, 3), (20, 4)])
def test_segments_after_the_end_of_the_audio_are_skipped(duration, nSegment):
    model = smallModel()
    starts = []

    def transcribeFrames(frames, **kwargs):
        # every segment contains a part of the audio, except when there is no audio
        assert duration == 0 or frames.any()
        starts.append(kwargs["forcedStartPos"])
        return [[Note(0.1, 0.2, 60, 80)]], [0]*90

    model.transcribeFrames = transcribeFrames
    model.transcribe(torch.ones(int(duration*44100), 1))
    assert len(starts) == nSegment


@torch.no_grad()
def test_the_pretrained_model_finds_nothing_in_silence():
    # so nothing is lost with the segments that are skipped
    conf = ModelConfig()
    conf.__dict__.update(json.loads(PRETRAINED.with_suffix(".conf").read_text())["Model"]["config"])
    model = TransKun(conf).eval()
    model.load_state_dict(torch.load(PRETRAINED, map_location="cpu")["state_dict"])

    crf, _ = model.processFramesBatch(torch.zeros(1, 2, 691, 4096))
    begin, end = torch.tril_indices(691, 691).flip(0)
    # an interval is only an event if its score is positive
    assert crf.score[end, begin].max() < 0
