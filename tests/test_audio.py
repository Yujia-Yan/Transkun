"""
Reading audio files through ffmpeg.
"""
import shutil
import subprocess
import wave

import numpy as np
import pytest

from transkun.transcribe import readAudio

FS = 48000

needsFFmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None,
                                 reason="ffmpeg is not installed")


def samples(nChannel, seconds=0.5):
    rng = np.random.default_rng(0)
    return rng.integers(-2**15, 2**15, size=(int(FS*seconds), nChannel), dtype=np.int16)


def writeWav(path, data):
    with wave.open(str(path), "wb") as f:
        f.setnchannels(data.shape[1])
        f.setsampwidth(2)
        f.setframerate(FS)
        f.writeframes(data.astype("<i2").tobytes())


def convert(source, target, *options):
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(source), *options, str(target)], check=True)


@needsFFmpeg
@pytest.mark.parametrize("nChannel", [1, 2])
def test_wav_samples_are_exact(tmp_path, nChannel):
    data = samples(nChannel)
    writeWav(tmp_path/"a.wav", data)

    fs, y = readAudio(tmp_path/"a.wav")
    assert fs == FS and y.dtype == np.float32
    assert np.array_equal(y, np.float32(data)/2**15)

    fs, y = readAudio(tmp_path/"a.wav", normalize=False)
    assert np.array_equal(y, data)


@needsFFmpeg
@pytest.mark.parametrize("name, options", [("a.flac", []),
                                           ("24 bit é.wav", ["-acodec", "pcm_s24le"]),
                                           ("float.wav", ["-acodec", "pcm_f32le"])])
def test_lossless_formats(tmp_path, name, options):
    data = samples(2)
    writeWav(tmp_path/"source.wav", data)
    convert(tmp_path/"source.wav", tmp_path/name, *options)

    fs, y = readAudio(str(tmp_path/name))
    assert fs == FS
    assert np.array_equal(y, np.float32(data)/2**15)


@needsFFmpeg
@pytest.mark.parametrize("name", ["a.mp3", "a.ogg", "a.m4a"])
def test_lossy_formats(tmp_path, name):
    t = np.arange(FS)/FS
    data = np.int16(8000*np.sin(2*np.pi*440*t))[:, None].repeat(2, axis=1)
    writeWav(tmp_path/"source.wav", data)
    convert(tmp_path/"source.wav", tmp_path/name)

    fs, y = readAudio(tmp_path/name)
    assert fs == FS and y.shape[1] == 2
    assert abs(len(y)-FS) < 0.1*FS
    assert np.abs(np.fft.rfft(y[:, 0]*np.hanning(len(y)))).argmax()*FS/len(y) == pytest.approx(440, abs=2)


def test_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError, match="nothing.mp3"):
        readAudio(tmp_path/"nothing.mp3")


@needsFFmpeg
def test_file_that_is_not_audio(tmp_path):
    (tmp_path/"text.mp3").write_text("this is not audio")
    with pytest.raises(RuntimeError, match="text.mp3"):
        readAudio(tmp_path/"text.mp3")


def test_missing_ffmpeg(tmp_path, monkeypatch):
    writeWav(tmp_path/"a.wav", samples(1))

    def notFound(*args, **kwargs):
        raise FileNotFoundError()
    monkeypatch.setattr(subprocess, "run", notFound)
    with pytest.raises(RuntimeError, match="requires ffmpeg"):
        readAudio(tmp_path/"a.wav")
