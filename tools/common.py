"""
Shared by the scripts of this folder: load any version of the package, read
audio, and record what a transcription returns.
"""
import json
import math
import subprocess
import sys
import types
import warnings
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
LOCAL = ROOT/"local"
AUDIO_TYPES = {".mp3", ".wav", ".flac", ".ogg", ".m4a"}


def provideTorchaudio():
    """ older versions of the package import torchaudio, only for this function """
    try:
        import torchaudio
    except ImportError:
        import torch

        def melscale_fbanks(n_freqs, f_min, f_max, n_mels, sample_rate):
            freqs = torch.linspace(0, sample_rate//2, n_freqs)
            mels = torch.linspace(*[2595*math.log10(1+f/700) for f in (f_min, f_max)], n_mels+2)
            points = 700*(10**(mels/2595)-1)
            width = points[1:]-points[:-1]
            slopes = points.unsqueeze(0)-freqs.unsqueeze(1)
            return torch.clamp(torch.min(-slopes[:, :-2]/width[:-1], slopes[:, 2:]/width[1:]), min=0)

        module = types.ModuleType("torchaudio")
        module.functional = types.SimpleNamespace(melscale_fbanks=melscale_fbanks)
        sys.modules["torchaudio"] = module


def loadModel(packageDir=ROOT, threads=None):
    """ load the pretrained model with the code found in packageDir/transkun """
    warnings.filterwarnings("ignore")
    packageDir = Path(packageDir).resolve()
    sys.path.insert(0, str(packageDir))
    provideTorchaudio()

    import torch
    import moduleconf
    import transkun
    assert Path(transkun.__file__).resolve().parent == packageDir/"transkun", transkun.__file__

    if threads is not None:
        torch.set_num_threads(threads)
    torch.set_grad_enabled(False)

    pretrained = packageDir/"transkun"/"pretrained"
    conf = moduleconf.parseFromFile(str(pretrained/"2.0.conf"))["Model"]
    model = conf.module.TransKun(conf=conf.config)
    checkpoint = torch.load(pretrained/"2.0.pt", map_location="cpu")
    model.load_state_dict(checkpoint["state_dict"], strict=False)
    model.eval()
    return model


def readAudio(path, fs, start=0, duration=None):
    """ always decoded the same way, whatever version of the package is used """
    import torch
    cut = ["-ss", str(start)] + ([] if duration is None else ["-t", str(duration)])
    out = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), *cut, "-vn",
                          "-ac", "2", "-ar", str(fs), "-f", "f32le", "-"],
                         capture_output=True, check=True).stdout
    return torch.from_numpy(np.frombuffer(out, np.float32).reshape(-1, 2).copy())


def findAudio(folders):
    return sorted(p for folder in folders for p in Path(folder).glob("*") if p.suffix.lower() in AUDIO_TYPES)


def packNote(n):
    return [float(n.start), float(n.end), int(n.pitch), int(n.velocity), bool(n.hasOnset), bool(n.hasOffset)]


def transcribe(model, audio):
    """
    returns {"segments": events of each segment before they are joined,
             "events": the final result}
    """
    segments = []
    original = model.transcribeFrames

    def record(*args, **kwargs):
        result = original(*args, **kwargs)
        # packed now, because transcribe() modifies the notes afterwards
        segments.append([packNote(n) for n in result[0][0]])
        return result

    model.transcribeFrames = record
    try:
        events = [packNote(n) for n in model.transcribe(audio)]
    finally:
        model.transcribeFrames = original
    return {"segments": segments, "events": events}


def save(path, result):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result))


def load(path):
    return json.loads(Path(path).read_text())
