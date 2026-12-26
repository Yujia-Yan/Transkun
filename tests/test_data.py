"""
Reading the audio and the notes of a dataset.
"""
import struct
import wave

import numpy as np
import pytest
from scipy.io import wavfile

from transkun.Data import (Note, createIndexEvents, querySingleInterval, readAudioSlice, readWavHeader,
                           readWavSamples, stackAudioSlices)

FS = 44100


def noise(nChannel, n=1000):
    return np.random.default_rng(0).uniform(-1, 1, size=(n, nChannel))


def write24(path, values):
    """ values: 24 bit integers, [nSample, nChannel] """
    with wave.open(str(path), "wb") as f:
        f.setnchannels(values.shape[1])
        f.setsampwidth(3)
        f.setframerate(FS)
        f.writeframes(values.astype("<i4").view(np.uint8).reshape(-1, 4)[:, :3].tobytes())


@pytest.mark.parametrize("nChannel", [1, 2])
@pytest.mark.parametrize("dtype", [np.int16, np.int32, np.float32, np.float64])
def test_wav_formats_match_scipy(tmp_path, dtype, nChannel):
    data = noise(nChannel)
    if np.issubdtype(dtype, np.integer):
        data = data*np.iinfo(dtype).max
    data = data.astype(dtype)
    wavfile.write(tmp_path/"a.wav", FS, data)

    header = readWavHeader(tmp_path/"a.wav")
    assert (header["fs"], header["nChannel"], header["nSamples"]) == (FS, nChannel, 1000)

    samples, fs = readWavSamples(tmp_path/"a.wav", normalize=False)
    assert fs == FS and samples.dtype == dtype
    assert np.array_equal(samples, data)

    samples, _ = readWavSamples(tmp_path/"a.wav", 100, 250)
    fullScale = np.iinfo(dtype).max if np.issubdtype(dtype, np.integer) else 1
    assert samples.dtype == np.float32
    assert np.array_equal(samples, np.divide(data[100:250], fullScale, dtype=np.float32, casting="unsafe"))


def test_wav_24_bits(tmp_path):
    values = np.array([[0, 1], [-1, 2**23-1], [-2**23, 1000], [-1000, 77]])
    write24(tmp_path/"a.wav", values)
    assert np.array_equal(readWavSamples(tmp_path/"a.wav", normalize=False)[0], values)
    assert np.allclose(readWavSamples(tmp_path/"a.wav", 1, 3)[0], values[1:3]/(2**23-1))


def test_wav_8_bits(tmp_path):
    wavfile.write(tmp_path/"a.wav", FS, np.array([0, 128, 255], dtype=np.uint8))
    assert np.allclose(readWavSamples(tmp_path/"a.wav")[0][:, 0], [-128/127, 0, 1])


def test_wav_extensible_with_other_chunks_and_unknown_size(tmp_path):
    data = np.arange(6, dtype="<i2")
    subformat = struct.pack("<H", 1)+bytes.fromhex("000000001000800000aa00389b71")
    fmt = struct.pack("<HHIIHHHHI", 0xFFFE, 2, FS, FS*4, 4, 16, 22, 16, 3)+subformat
    body = b"WAVE" + b"LIST"+struct.pack("<I", 3)+b"abc\0" + b"fmt "+struct.pack("<I", len(fmt))+fmt
    # the size written by a program that sends the file through a pipe
    body += b"data"+struct.pack("<I", 0xFFFFFFFF)+data.tobytes()
    (tmp_path/"a.wav").write_bytes(b"RIFF"+struct.pack("<I", 0xFFFFFFFF)+body)
    assert np.array_equal(readWavSamples(tmp_path/"a.wav", normalize=False)[0], data.reshape(3, 2))


@pytest.mark.parametrize("content", [b"", b"ID3 this is an mp3", b"RIFF\0\0\0\0WAVE"])
def test_wrong_files_are_explained(tmp_path, content):
    (tmp_path/"a.wav").write_bytes(content)
    with pytest.raises(ValueError, match="a.wav"):
        readWavHeader(tmp_path/"a.wav")


def test_slices_are_padded_outside_of_the_audio(tmp_path):
    data = noise(1, FS).astype(np.float32)
    wavfile.write(tmp_path/"a.wav", FS, data)

    before, _ = readAudioSlice(tmp_path/"a.wav", -0.5, 0.5)
    assert np.array_equal(before, np.concatenate([np.zeros((FS//2, 1)), data[:FS//2]]))
    after, _ = readAudioSlice(tmp_path/"a.wav", 0.5, 1.5)
    assert np.array_equal(after, np.concatenate([data[FS//2:], np.zeros((FS//2, 1))]))


def test_mono_and_stereo_files_can_be_mixed():
    mono, stereo = noise(1), noise(2, 1001)
    batch = stackAudioSlices([{"audioSlice": mono}, {"audioSlice": stereo}]).numpy()
    assert batch.shape == (2, 1000, 2)
    assert np.array_equal(batch[0], mono.repeat(2, axis=1))
    assert np.array_equal(batch[1], stereo[:1000])


def test_events_of_an_interval():
    rng = np.random.default_rng(0)
    starts = np.sort(rng.uniform(0, 100, 300))
    events = [Note(s, s+d, 60, 80) for s, d in zip(starts, rng.exponential(3, 300))]
    index = createIndexEvents(events)
    for begin in np.arange(0, 105, 0.7):
        expected = [i for i, n in enumerate(events) if n.start < begin+4 and n.end > begin]
        assert querySingleInterval(begin, begin+4, index).tolist() == expected
    assert querySingleInterval(0, 4, createIndexEvents([])).tolist() == []
