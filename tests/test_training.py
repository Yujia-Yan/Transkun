"""
The training commands, with a tiny model and a tiny dataset on the CPU.
"""
import json
import runpy
import sys
import types
from pathlib import Path

import numpy as np
import pytest
import torch
from scipy.io import wavfile

import transkun
from transkun.CRF import NeuralSemiCRFInterval
from transkun.Data import Note, writeMidi
from transkun.ModelTransformer import ModelConfig, TransKun

pytest.importorskip("torch_optimizer", reason="the packages for training are not installed")

from transkun import TrainUtil

FS = 44100
PRETRAINED = Path(transkun.__file__).parent/"pretrained"


class StopTraining(Exception):
    pass


class RecordingWriter:
    """ replaces tensorboard, and stops the training once an epoch has been validated and saved """
    scalars = []

    def __init__(self, path):
        self.validated = False

    def add_scalar(self, name, value, step):
        if self.validated and name == "Optimizer/lr":
            raise StopTraining
        self.validated = self.validated or name.startswith("val/")
        self.scalars.append((name, float(value), step))


@pytest.fixture
def run(monkeypatch):
    module = types.ModuleType("torch.utils.tensorboard")
    module.SummaryWriter = RecordingWriter
    monkeypatch.setitem(sys.modules, "torch.utils.tensorboard", module)

    def runModule(name, *args):
        RecordingWriter.scalars = []
        monkeypatch.setattr(sys, "argv", [name, *map(str, args)])
        monkeypatch.delitem(sys.modules, name, raising=False)
        runpy.run_module(name, run_name="__main__")
    return runModule


def melody(seed):
    """ a few decaying tones, and their notes """
    rng = np.random.default_rng(seed)
    x = np.zeros(6*FS)
    t = np.arange(int(0.4*FS))/FS
    notes = []
    for i in range(10):
        start, pitch = 0.5*i+0.3, int(rng.integers(50, 80))
        notes.append(Note(start, start+0.4, pitch, 80))
        begin = int(start*FS)
        x[begin:begin+len(t)] += 0.3*np.sin(2*np.pi*440*2**((pitch-69)/12)*t)*np.exp(-3*t)
    return x, notes


def writeDataset(folder, run, fs=FS):
    """ the files have different formats on purpose """
    folder.mkdir()
    rows = ["split,midi_filename,audio_filename,duration"]
    for i, split in enumerate(["train", "train", "validation", "validation"]):
        x, notes = melody(i)
        x = x[:, None].repeat(1+i%2, axis=1)
        wavfile.write(folder/"{}.wav".format(i), fs, np.int16(x*32767) if i<2 else np.float32(x))
        writeMidi(notes).write(str(folder/"{}.mid".format(i)))
        rows.append("{0},{1}.mid,{1}.wav,6.0".format(split, i))
    (folder/"meta.csv").write_text("\n".join(rows))
    run("transkun.createDatasetMaestro", folder, folder/"meta.csv", folder/"pt")

    conf = json.loads((PRETRAINED/"2.0.conf").read_text())
    conf["Model"]["config"].update(baseSize=8, nHead=2, nLayers=1, nExtraWins=1,
                                   segmentSizeInSecond=2, segmentHopSizeInSecond=1)
    (folder/"conf.json").write_text(json.dumps(conf))


def trainingArguments(folder, checkpoint, *options):
    return ["transkun.train", checkpoint, "--nProcess", 1, "--datasetPath", folder,
            "--datasetMetaFile_train", folder/"pt"/"train.pickle", "--datasetMetaFile_val", folder/"pt"/"val.pickle",
            "--modelConf", folder/"conf.json", "--batchSize", 4, "--dataLoaderWorkers", 0, *options]


def test_train_resume_and_transcribe(tmp_path, run, capsys):
    folder, checkpoint = tmp_path/"data", tmp_path/"model.pt"
    writeDataset(folder, run)

    with pytest.raises(StopTraining):
        run(*trainingArguments(folder, checkpoint))
    steps = [step for name, _, step in RecordingWriter.scalars if name == "Loss/train"]
    assert steps == list(range(len(steps))) and len(steps) >= 2
    assert {"val/f1", "val/meanNLL"} <= {name for name, _, _ in RecordingWriter.scalars}
    assert all(np.isfinite(value) for _, value, _ in RecordingWriter.scalars)

    # continue from the saved file
    with pytest.raises(StopTraining):
        run(*trainingArguments(folder, checkpoint, "--initWeights", PRETRAINED/"2.0.pt"))
    resumed = [step for name, _, step in RecordingWriter.scalars if name == "Loss/train"]
    assert resumed[0] > steps[-1]
    assert "--initWeights is ignored" in capsys.readouterr().out

    # start another training from the weights of the first one
    with pytest.raises(StopTraining):
        run(*trainingArguments(folder, tmp_path/"tuned.pt", "--initWeights", checkpoint))
    assert RecordingWriter.scalars[0][2] == 0

    # a trained model can be used directly
    run("transkun.transcribe", folder/"0.wav", tmp_path/"out.mid", "--weight", checkpoint, "--conf", folder/"conf.json")
    assert (tmp_path/"out.mid").exists()


def test_wrong_sampling_rate_is_refused(tmp_path, run):
    writeDataset(tmp_path/"data", run, fs=48000)
    with pytest.raises(ValueError, match="2 of the 2 audio files do not have the sampling rate of the model, 44100 Hz.*48000 Hz"):
        run(*trainingArguments(tmp_path/"data", tmp_path/"model.pt"))


def test_dataset_smaller_than_a_batch_is_refused(tmp_path, run):
    writeDataset(tmp_path/"data", run)
    with pytest.raises(ValueError, match="smaller --batchSize"):
        run(*trainingArguments(tmp_path/"data", tmp_path/"model.pt", "--batchSize", 1000))


def smallConf():
    conf = ModelConfig()
    conf.baseSize, conf.nHead, conf.nLayers, conf.nExtraWins = 8, 2, 1, 1
    return conf


def initialize(**options):
    torch.manual_seed(0)
    return TrainUtil.initializeCheckpoint(TransKun, "cpu", options.pop("max_lr", 2e-4), 1e-4, 1000, smallConf(), **options)


def example(seconds=2):
    x, notes = melody(0)
    audio = torch.from_numpy(np.float32(x[:seconds*FS, None]))
    return audio.unsqueeze(0), [[n for n in notes if n.end < seconds]]


def test_the_loss_goes_down():
    _, _, model, _, _, optimizer, _ = initialize(max_lr=2e-2)
    for group in optimizer.param_groups:
        group["lr"] = 5e-3
    audio, notes = example()

    losses = []
    for _ in range(25):
        optimizer.zero_grad()
        loss = -model.log_prob(audio, notes).sum()
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    assert losses[-1] < 0.5*losses[0]


def test_gradient_of_the_crf_matches_autograd():
    torch.manual_seed(0)
    score, noise = torch.randn(25, 25, 3, dtype=torch.double), torch.randn(24, 3, dtype=torch.double)
    gradients = []
    for noBackward in (False, True):
        s, n = score.clone().requires_grad_(), noise.clone().requires_grad_()
        logZ = NeuralSemiCRFInterval(s, n).computeLogZ(noBackward=noBackward)
        (logZ*torch.tensor([1.0, 2.0, 3.0])).sum().backward()
        # only the intervals that begin before their end are used
        gradients.append((logZ, s.grad*torch.ones(25, 25).tril().unsqueeze(-1), n.grad))
    for fast, reference in zip(*gradients):
        assert torch.allclose(fast, reference)


def test_batch_without_any_note():
    _, _, model, _, _, _, _ = initialize()
    audio, _ = example()
    (-model.log_prob(audio, [[]]).sum()).backward()
    with torch.no_grad():
        assert model.computeStats(audio, [[]])["nGT"] == 0

    # the parameters that have not been used must not stop the processes that wait for their gradient
    unused = [p for p in model.parameters() if p.grad is None]
    assert len(unused) > 0
    TrainUtil.average_gradients(model, 2, parallel=False)


def test_validation_of_a_model_that_finds_nothing():
    _, _, model, _, _, _, _ = initialize()
    model.scorer.map[0].weight.data.zero_()
    model.scorer.map[0].bias.data.fill_(-1)
    model.scorer.map[0].bias.data[:32] = 1
    audio, notes = example()
    result = TrainUtil.doValidation(model.eval(), [[{"audioSlice": audio[0].numpy(), "notes": notes[0]}]], False, "cpu")
    assert (result["precision"], result["recall"], result["f1"]) == (0, 0, 0)


def test_initial_weights(tmp_path, capsys):
    source = initialize()[2]
    for p in source.parameters():
        p.data.add_(1)
    weights = source.state_dict()

    # like the published checkpoints
    torch.save({"state_dict": weights}, tmp_path/"published.pt")
    _, _, model, _, best, _, _ = initialize(initWeights=tmp_path/"published.pt")
    for name, value in weights.items():
        assert torch.equal(model.state_dict()[name], value) and torch.equal(best[name], value)

    # the best weights are preferred, and what is missing is reported
    missing = "backbone.inputConv.bias"
    torch.save({"state_dict": {}, "best_state_dict": {k: v for k, v in weights.items() if k != missing}}, tmp_path/"trained.pt")
    model = initialize(initWeights=tmp_path/"trained.pt")[2]
    assert torch.equal(model.scorer.map[0].weight, source.scorer.map[0].weight)
    assert missing in capsys.readouterr().out


def test_initial_weights_of_another_architecture_are_refused():
    with pytest.raises(ValueError, match="The model conf must be the one of these weights"):
        initialize(initWeights=PRETRAINED/"2.0.pt")
