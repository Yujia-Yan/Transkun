"""
Transcribing files, from Python and with the command transkun.
"""
import json
import shutil
import subprocess
import sys

import numpy as np
import pretty_midi
import pytest
import torch
from scipy.io import wavfile

from transkun import Model_ablation, ModelTransformer
from transkun.transcribe import loadModel, transcribeAudio, transcribeFile, writeMidi

pytestmark = pytest.mark.skipif(shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None,
                                reason="ffmpeg is not installed")


@pytest.fixture(scope="module")
def files(tmp_path_factory):
    """ a small model that is not trained, and an audio file with another sampling rate """
    folder = tmp_path_factory.mktemp("transcribe")
    conf = ModelTransformer.ModelConfig()
    conf.baseSize, conf.nHead, conf.nLayers, conf.nExtraWins = 8, 2, 1, 1
    (folder/"model.conf").write_text(json.dumps(
        {"Model": {"module": "transkun.ModelTransformer", "configClassName": "Config", "config": conf.__dict__}}))

    torch.manual_seed(0)
    model = ModelTransformer.TransKun(conf)
    # otherwise it does not find any event
    model.scorer.map[0].weight.data *= 8
    torch.save({"state_dict": model.state_dict()}, folder/"model.pt")

    x = np.random.default_rng(0).normal(size=(48000*20, 2))*np.linspace(0.01, 0.2, 48000*20)[:, None]
    wavfile.write(folder/"input.wav", 48000, np.int16(x*32767))
    return folder


def load(files):
    return loadModel(files/"model.pt", files/"model.conf")


def values(notes):
    return [(n.start, n.end, n.pitch, n.velocity) for n in notes]


def test_transcribeFile(files, capsys):
    calls = []
    notes = transcribeFile(files/"input.wav", load(files), onProgress=lambda *args: calls.append(args))
    assert len(notes) > 100
    assert [n.start for n in notes] == sorted(n.start for n in notes)

    # 20 s of audio are covered by 4 segments
    assert calls == [(i, 4) for i in range(5)]

    # nothing else is affected in the program that calls it
    assert torch.is_grad_enabled()
    assert capsys.readouterr() == ("", "")

    # the options of the model can be given
    assert values(transcribeFile(files/"input.wav", load(files), stepInSecond=16)) != values(notes)


def test_transcribeAudio(files):
    fs, samples = wavfile.read(files/"input.wav")
    samples = np.float32(samples)/2**15
    model = load(files)
    assert values(transcribeAudio(samples, fs, model)) == values(transcribeFile(files/"input.wav", model))


def test_command_gives_the_same_notes(files):
    command = [sys.executable, "-m", "transkun.transcribe", files/"input.wav", files/"output.mid",
               "--weight", files/"model.pt", "--conf", files/"model.conf"]
    result = subprocess.run(list(map(str, command)), capture_output=True, text=True, cwd=ModelTransformer.__file__.rsplit("transkun", 1)[0])
    # the progress is only shown in a terminal
    assert (result.returncode, result.stdout, result.stderr) == (0, "", "")

    writeMidi(transcribeFile(files/"input.wav", load(files))).write(str(files/"expected.mid"))
    a, b = [pretty_midi.PrettyMIDI(str(files/name)).instruments[0] for name in ("output.mid", "expected.mid")]
    assert [str(n) for n in a.notes] == [str(n) for n in b.notes] and len(a.notes) > 100
    assert [str(c) for c in a.control_changes] == [str(c) for c in b.control_changes]


def test_the_default_model_is_the_one_shipped_with_the_code():
    model = loadModel()
    assert not model.training
    assert sum(p.numel() for p in model.parameters()) == 13613711


def test_short_segments_give_a_warning(files):
    with pytest.warns(UserWarning, match="trained with segments of 16 s, it misses many notes with segments of 8 s"):
        transcribeFile(files/"input.wav", load(files), segmentSizeInSecond=8, stepInSecond=4)


def test_progress_of_the_first_version_of_the_model():
    torch.manual_seed(0)
    model = Model_ablation.TransKun(Model_ablation.ModelConfig()).eval()
    calls = []
    transcribeAudio(np.zeros((44100, 1), np.float32), 44100, model, segmentSizeInSecond=4, stepInSecond=2,
                    onProgress=lambda *args: calls.append(args))
    assert calls == [(i, 3) for i in range(4)]
