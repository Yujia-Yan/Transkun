"""
The tools that measure the live mode.
"""
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent/"tools"))

import benchmark_live
import conditions

FS = 44100


def tone(seconds=3, frequency=440.0, nChannel=2):
    t = torch.arange(round(seconds*FS))/FS
    return (0.1*torch.sin(2*torch.pi*frequency*t)).unsqueeze(1).repeat(1, nChannel)


@pytest.mark.parametrize("name", [*conditions.CONDITIONS, "phone+room+fan"])
def test_condition_is_always_the_same(name):
    x = tone()
    y = conditions.apply(name, x, FS)
    assert len(y) == len(x)
    assert y.isfinite().all() and y.abs().max() <= 1
    assert not torch.equal(y.mean(1), x.mean(1))
    assert torch.equal(y, conditions.apply(name, x, FS))


@pytest.mark.parametrize("name", conditions.NOISES)
def test_noise_has_the_expected_loudness(name):
    x = tone()
    noise = conditions.apply(name, x, FS)-x
    ratio = 20*torch.log10(conditions.loudness(x)/conditions.loudness(noise))
    assert ratio.item() == pytest.approx(conditions.SNR, abs=0.1)


def test_detuning_changes_the_pitch_and_the_speed():
    audio, speed = benchmark_live.degrade(tone(4, 440), FS, cents=50)
    assert speed == pytest.approx(1.0293, abs=1e-4)
    assert len(audio) == pytest.approx(4*FS/speed, abs=2)
    spectrum = torch.fft.rfft(audio[:, 0]).abs()
    assert spectrum.argmax().item()*FS/len(audio) == pytest.approx(440*speed, abs=0.5)

    same, speed = benchmark_live.degrade(tone(1), FS)
    assert speed == 1 and torch.equal(same, tone(1))


class ScriptedLive:
    """ sends each note after a known amount of sound """
    fs = FS

    def __init__(self):
        self.n = 0

    def feed(self, samples):
        from transkun.Live import LiveEvent
        before, self.n = self.n/FS, self.n+len(samples)
        return [LiveEvent("noteOn", t, 60, 50) for t in (0.5,) if before < t+0.1 <= self.n/FS]

    def stop(self):
        from transkun.Live import LiveEvent
        return [LiveEvent("noteOff", 0.9, 60)]


def test_events_are_kept_with_the_moment_when_they_are_sent():
    result = benchmark_live.playLive(ScriptedLive(), torch.zeros(FS, 1), 0.25)
    assert result["events"] == [["noteOn", 0.5, 60, 50, 0.75], ["noteOff", 0.9, 60, None, 1.0]]
    assert len(result["updates"]) == 4
    assert benchmark_live.pairEvents(result["events"]) == [[0.5, 0.9, 60, 50, True, True]]
    assert benchmark_live.delays(result, "On") == [0.25]


def test_delays_contain_the_computing_time_in_real_time():
    result = benchmark_live.playLive(ScriptedLive(), torch.zeros(FS, 1))
    sent = result["events"][0][4]
    # the shortest time between two updates, and what the update took
    assert 0.6 <= sent < 0.8
    assert len(result["updates"]) == 10
