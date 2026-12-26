"""
The model exported to ONNX must give the same events as PyTorch.
"""
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

pytest.importorskip("onnxruntime", reason="the packages for ONNX are not installed")
pytest.importorskip("onnxscript", reason="the packages for ONNX are not installed")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent/"tools"))

import transcribe_onnx
import transkun.exportOnnx
from transkun.exportOnnx import Attributes, GroupNormByAxis, Network, continuousBernoulliMean, exportOnnx, numberOfFrames
from transkun.ModelTransformer import ModelConfig, TransKun
from transkun.Util import makeFrame


@pytest.fixture(scope="module")
def exported(tmp_path_factory):
    """ a small model that is not trained, and its export """
    torch.manual_seed(0)
    conf = ModelConfig()
    conf.baseSize, conf.nHead, conf.nLayers, conf.nExtraWins = 8, 2, 1, 2
    conf.segmentSizeInSecond, conf.segmentHopSizeInSecond = 4, 2
    model = TransKun(conf).eval()
    # to get events
    model.scorer.map[0].weight.data *= 8

    folder = tmp_path_factory.mktemp("onnx")
    exportOnnx(model, folder)
    return model, folder


def noise(seconds, nChannel=2):
    x = np.random.default_rng(0).normal(size=(int(seconds*44100), nChannel))
    return np.float32(x*np.linspace(0.01, 0.3, len(x))[:, None])


@torch.no_grad()
def test_network(exported):
    model, folder = exported
    transcriber = transcribe_onnx.load(folder)
    segment = noise(4).T

    frames = makeFrame(torch.from_numpy(segment), model.hopSize, model.windowSize).unsqueeze(0)
    normalized = (frames-frames.mean())/(frames.std()+1e-8)
    expected = model.framewiseFeatureExtractor(normalized)[0]
    features = transcriber.computeFeatures(segment)
    assert features.shape == tuple(expected.shape)
    assert np.allclose(features, expected, atol=1e-4)

    ctx = model.computeContext(frames)
    q, k, diag = model.scorer.project(ctx)
    outputs = transcriber.network(features)
    for output, reference in zip(outputs, (ctx[0], q[0], k[0], diag[0].squeeze(-1))):
        assert output.shape == tuple(reference.shape)
        assert np.allclose(output, reference, atol=2e-3)


@torch.no_grad()
def test_attributes(exported):
    model, folder = exported
    ctx = np.random.default_rng(0).normal(size=(200, 2, model.conf.baseSize*model.conf.scoringExpansionFactor)).astype(np.float32)
    outputs = transcribe_onnx.load(folder).attributes(ctx)
    references = Attributes(model)(torch.from_numpy(ctx))
    assert np.array_equal(outputs[0], references[0])
    for output, reference in zip(outputs[1:], references[1:]):
        assert np.allclose(output, reference, atol=1e-5)


def test_group_norm_by_axis():
    torch.manual_seed(0)
    norm = torch.nn.GroupNorm(4, 16)
    norm.weight.data.normal_()
    norm.bias.data.normal_()
    x = torch.randn(2, 16, 30, 40)*3+1
    assert torch.allclose(GroupNormByAxis(norm)(x), norm(x), atol=1e-5)


def test_the_export_does_not_modify_the_model(exported):
    model, _ = exported
    assert any(isinstance(module, torch.nn.GroupNorm) for module in model.backbone.downConv)


def test_mean_of_the_continuous_bernoulli():
    logits = torch.linspace(-15, 15, 100001)
    # the definition, in double precision and away from zero where it cannot be computed directly
    x = logits.double()
    valid = x.abs() > 0.01
    expected = 1/(1-torch.exp(-x))-1/x
    result = continuousBernoulliMean(logits).double()
    assert (result-expected)[valid].abs().max() < 1e-6
    assert torch.allclose(result[~valid], 0.5+x[~valid]/12, atol=1e-6)

    # the same as the distribution used by the model, up to its rounding errors, also for extreme values
    logits = torch.cat([logits, torch.tensor([-100.0, -20.0, -16.0, 16.0, 20.0, 100.0])])
    result = continuousBernoulliMean(logits)
    reference = torch.distributions.ContinuousBernoulli(logits=logits).mean
    assert torch.allclose(result, reference, atol=5e-3)
    assert torch.allclose(result[-6:], reference[-6:], atol=1e-4)


@pytest.mark.parametrize("seconds, nChannel", [(9, 2), (4.1, 1), (0.5, 1), (0, 1)])
@torch.no_grad()
def test_same_events_from_the_same_numbers(exported, monkeypatch, seconds, nChannel):
    """
    A model that is not trained hesitates all the time and gives many events without duration, so the
    least rounding changes some of them. The steps are compared here with the same numbers on both sides.
    """
    monkeypatch.setattr(transkun.exportOnnx, "continuousBernoulliMean",
                        lambda logits: torch.distributions.ContinuousBernoulli(logits=logits).mean)
    monkeypatch.setattr(transkun.exportOnnx, "GroupNormByAxis", lambda norm: norm)
    model, folder = exported
    audio = noise(seconds, nChannel)
    expected = model.transcribe(torch.from_numpy(audio))

    def computeFeatures(segment):
        frames = makeFrame(torch.from_numpy(segment), model.hopSize, model.windowSize).unsqueeze(0)
        return model.framewiseFeatureExtractor((frames-frames.mean())/(frames.std()+1e-8))[0]

    network = Network(model, numberOfFrames(model))
    transcriber = transcribe_onnx.Transcriber(folder, lambda x: [v.numpy() for v in network(x.contiguous())],
                                              lambda x: [v.numpy() for v in Attributes(model)(torch.from_numpy(x))])
    transcriber.computeFeatures = computeFeatures
    result = transcriber.transcribe(audio)

    order = lambda events: sorted((e.pitch, e.start, e.end, e.velocity) for e in events)
    assert len(result) == len(expected)
    for a, b in zip(order(result), order(expected)):
        assert a == pytest.approx(b, abs=1e-6)
    if seconds > 4:
        assert len(result) > 1000
        assert max(e.end-e.start for e in result) > 1


def test_example_works_without_torch(exported, tmp_path):
    _, folder = exported
    np.int16(noise(1)*32767).tofile(tmp_path/"a.raw")
    # the script itself verifies that torch has not been loaded
    code = ("import sys, numpy as np; sys.path.insert(0, sys.argv[1]); import transcribe_onnx as t;"
            "x = np.fromfile(sys.argv[3], np.int16).reshape(-1, 2)/np.float32(32768);"
            "t.writeMidi(t.load(sys.argv[2]).transcribe(x), sys.argv[4]); assert 'torch' not in sys.modules")
    subprocess.run([sys.executable, "-c", code, transcribe_onnx.__file__.rsplit("transcribe_onnx", 1)[0],
                    str(folder), str(tmp_path/"a.raw"), str(tmp_path/"a.mid")], check=True)
    assert (tmp_path/"a.mid").stat().st_size > 0


def test_models_with_another_scorer_are_refused(tmp_path):
    conf = ModelConfig()
    conf.baseSize, conf.nHead, conf.nLayers = 8, 2, 1
    model = TransKun(conf)
    model.scorer.lengthScaling = "sqrt"
    with pytest.raises(ValueError, match="inner product"):
        exportOnnx(model, tmp_path)
