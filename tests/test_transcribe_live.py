"""
The command transkunLive, without microphone, MIDI port or model.
"""
import io
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from transkun import transcribeLive
from transkun.Live import LiveEvent
from transkun.transcribeLive import JsonLines, Microphone, MidiPort, Recording, findInputs, listen

ROOT = Path(__file__).resolve().parent.parent
FS = 44100


class PortAudioError(Exception):
    pass


class FakeSoundDevice:
    """ two microphones, each one given by a slow and a fast system, and an output """
    PortAudioError = PortAudioError

    def __init__(self, rates=(44100,), refused=(), rawIsRefused=False):
        self.systems = [{"name": "MME", "default_input_device": 0}, {"name": "Windows WASAPI", "default_input_device": 3}]
        self.devices = [dict(name=name, hostapi=api, max_input_channels=n, default_samplerate=48000.0)
                        for name, api, n in (("Laptop microphone", 0, 1), ("Audio interface", 0, 8), ("Speakers", 0, 0),
                                             ("Laptop microphone", 1, 1), ("Audio interface", 1, 8))]
        self.default = SimpleNamespace(device=[0, 2])
        self.rates, self.refused, self.rawIsRefused = rates, refused, rawIsRefused
        self.streams = []

    def query_hostapis(self, number=None):
        return self.systems if number is None else self.systems[number]

    def query_devices(self, number=None):
        return self.devices if number is None else self.devices[number]

    def WasapiSettings(self):
        return SimpleNamespace(_streaminfo=SimpleNamespace(streamOption=0))

    def check_input_settings(self, device, channels, dtype, extra_settings, samplerate):
        if samplerate not in self.rates:
            raise PortAudioError("Invalid sample rate")

    def InputStream(self, samplerate, device, channels, dtype, latency, extra_settings, callback):
        if device in self.refused or (self.rawIsRefused and extra_settings is not None):
            raise PortAudioError("Device unavailable")
        # the other systems do not accept the settings of WASAPI
        assert extra_settings is None or self.devices[device]["hostapi"] == 1
        stream = SimpleNamespace(samplerate=samplerate, device=device, channels=channels, callback=callback, active=False,
                                 isRaw=extra_settings is not None and extra_settings._streaminfo.streamOption == 1)
        stream.start = lambda: setattr(stream, "active", True)
        stream.close = lambda: setattr(stream, "active", False)
        self.streams.append(stream)
        return stream


@pytest.fixture
def soundDevice(monkeypatch):
    def use(**options):
        fake = FakeSoundDevice(**options)
        monkeypatch.setattr(transcribeLive, "importSoundDevice", lambda: fake)
        return fake
    return use


def test_fastest_system_is_preferred():
    sd = FakeSoundDevice()
    assert findInputs(sd) == [3, 0]
    assert findInputs(sd, "interface") == [4, 1]
    assert findInputs(sd, "1") == findInputs(sd, 1) == [1]


@pytest.mark.parametrize("device", ["2", "17", "piano"])
def test_unknown_input(device):
    with pytest.raises(RuntimeError, match="--listDevices"):
        findInputs(FakeSoundDevice(), device)


def test_no_microphone_at_all():
    sd = FakeSoundDevice()
    sd.systems = [{"name": "ALSA", "default_input_device": -1}]
    sd.default.device = [-1, 2]
    with pytest.raises(RuntimeError, match="no microphone"):
        findInputs(sd)


def test_microphone_gives_everything_that_has_been_recorded(soundDevice):
    sd = soundDevice()
    microphone = Microphone(FS, "interface")
    stream, = sd.streams
    assert (stream.device, stream.channels, stream.samplerate) == (4, 2, FS)
    microphone.start()

    # the sound card uses the same memory for each block
    block = np.ones((100, 2), np.float32)
    stream.callback(block, 100, None, None)
    block[:] = 2
    stream.callback(block, 100, None, None)
    samples = microphone.read()
    assert samples.shape == (200, 2)
    assert (samples[:100] == 1).all() and (samples[100:] == 2).all()

    # nothing new
    assert len(microphone.read()) == 0
    microphone.stop()
    with pytest.raises(RuntimeError, match="has stopped"):
        microphone.read()


def test_noise_canceling_is_avoided(soundDevice):
    # it is made for the voice, and removes the piano
    sd = soundDevice()
    Microphone(FS)
    assert [(s.device, s.isRaw) for s in sd.streams] == [(3, True)]


def test_noise_canceling_is_accepted_when_there_is_no_choice(soundDevice, monkeypatch):
    sd = soundDevice(rawIsRefused=True)
    Microphone(FS)
    assert [(s.device, s.isRaw) for s in sd.streams] == [(3, False)]

    # a version of sounddevice where the option can not be set
    sd = soundDevice()
    monkeypatch.setattr(sd, "WasapiSettings", lambda: SimpleNamespace())
    Microphone(FS)
    assert [(s.device, s.isRaw) for s in sd.streams] == [(3, False)]


def test_other_system_is_used_when_the_first_one_refuses(soundDevice):
    sd = soundDevice(refused=[3])
    Microphone(FS)
    assert [s.device for s in sd.streams] == [0]


def test_microphone_that_can_not_be_opened(soundDevice):
    soundDevice(refused=[0, 3])
    with pytest.raises(RuntimeError, match="cannot open the audio input: Device unavailable"):
        Microphone(FS)


def test_sound_is_converted_to_the_rate_of_the_model(soundDevice):
    sd = soundDevice(rates=(48000,))
    microphone = Microphone(FS)
    stream, = sd.streams
    assert stream.samplerate == 48000
    microphone.start()

    t = np.arange(48000)/48000
    sound = np.sin(2*np.pi*440*t).astype(np.float32)[:, None]
    received = []
    for begin in range(0, 48000, 480):
        stream.callback(sound[begin:begin+480], 480, None, None)
        received.append(microphone.read())
    received = np.concatenate(received)
    # a few samples are kept for the next block
    assert FS*0.97 < len(received) <= FS
    expected = np.sin(2*np.pi*440*np.arange(len(received))/FS)
    assert np.abs(received[1000:, 0]-expected[1000:]).max() < 0.01


def test_recording_is_played_at_its_own_speed(monkeypatch):
    now = [100.0]
    monkeypatch.setattr(transcribeLive.time, "monotonic", lambda: now[0])
    monkeypatch.setattr(transcribeLive.time, "sleep", lambda t: now.__setitem__(0, now[0]+t))
    monkeypatch.setattr(transcribeLive, "readAudio", lambda path: (FS, np.arange(FS, dtype=np.float32)[:, None]))

    recording = Recording(FS, "song.wav")
    recording.start()
    first = recording.read()
    assert len(first) == pytest.approx(0.02*FS, abs=2)
    # the program has been busy
    now[0] += 0.5
    second = recording.read()
    assert len(first)+len(second) == pytest.approx(0.52*FS, abs=2)
    now[0] += 5
    third = recording.read()
    assert np.array_equal(np.concatenate([first, second, third])[:, 0], np.arange(FS))
    assert recording.read() is None


def test_lines():
    stream = io.StringIO()
    lines = JsonLines(stream)
    lines.write(type="begin", time=0.0)
    for event in (LiveEvent("noteOn", 1.23456, 60, 72), LiveEvent("noteOff", 2.0, 60), LiveEvent("pedalOn", 2.5, -64),
                  LiveEvent("pedalOff", 3.0, -67)):
        lines.send(event)
    assert [json.loads(line) for line in stream.getvalue().splitlines()] == [
        {"type": "begin", "time": 0.0},
        {"type": "noteOn", "time": 1.235, "pitch": 60, "velocity": 72},
        {"type": "noteOff", "time": 2.0, "pitch": 60},
        {"type": "pedalOn", "time": 2.5, "pedal": "sustain"},
        {"type": "pedalOff", "time": 3.0, "pedal": "soft"}]


class FakePort:
    def __init__(self):
        self.messages = []

    def send(self, message):
        self.messages.append(str(message))

    def reset(self):
        self.messages.append("reset")

    def close(self):
        self.messages.append("close")


@pytest.fixture
def midiOutputs(monkeypatch):
    opened = {}
    backend = SimpleNamespace(open_output=lambda name: opened.setdefault(name, FakePort()))
    monkeypatch.setattr(transcribeLive, "findMidiOutputs", lambda: (backend, ["Synth 1", "Synth 10", "loopMIDI Port"]))
    return opened


def test_midi_messages(midiOutputs):
    output = MidiPort("loopmidi")
    for event in (LiveEvent("noteOn", 1, 60, 72), LiveEvent("noteOn", 1, 61, 0), LiveEvent("noteOff", 2, 60),
                  LiveEvent("pedalOn", 2, -64), LiveEvent("pedalOff", 3, -64)):
        output.send(event)
    output.close()
    assert midiOutputs["loopMIDI Port"].messages == [
        "note_on channel=0 note=60 velocity=72 time=0",
        # a velocity of 0 would mean the end of the note
        "note_on channel=0 note=61 velocity=1 time=0",
        "note_off channel=0 note=60 velocity=64 time=0",
        "control_change channel=0 control=64 value=127 time=0",
        "control_change channel=0 control=64 value=0 time=0",
        "reset", "close"]


def test_midi_port_is_found_by_its_name(midiOutputs):
    # the exact name is preferred
    assert MidiPort("Synth 1").name == "Synth 1"
    assert MidiPort("synth 10").name == "Synth 10"
    with pytest.raises(RuntimeError, match="no MIDI output is called Piano.*Synth 1, Synth 10, loopMIDI Port"):
        MidiPort("Piano")


class FakeLive:
    """ one note for each block, that is held until the end """
    fs = 100

    def __init__(self):
        self.nSample = 0

    def feed(self, samples):
        self.nSample += len(samples)
        return [LiveEvent("noteOn", self.nSample/100, 60+self.nSample//10, 50)]

    def stop(self):
        return [LiveEvent("noteOff", self.nSample/100, 61)]


class FakeSource:
    def __init__(self, lengths):
        self.blocks = [np.zeros((n, 1), np.float32) for n in lengths]
        self.state = []

    def start(self):
        self.state.append("start")

    def read(self):
        block = self.blocks.pop(0) if self.blocks else None
        if isinstance(block, Exception):
            raise block
        return block

    def stop(self):
        self.state.append("stop")


class Collect:
    def __init__(self):
        self.events = []

    def send(self, event):
        self.events.append((event.type, event.pitch))


def test_events_go_to_all_the_outputs():
    outputs = [Collect(), Collect()]
    source = FakeSource([10, 0, 10])
    heard = []
    listen(FakeLive(), source, outputs, onSound=heard.append)
    assert outputs[0].events == outputs[1].events == [("noteOn", 61), ("noteOn", 62), ("noteOff", 61)]
    assert [len(x) for x in heard] == [10, 10]
    assert source.state == ["start", "stop"]


def test_notes_are_released_when_it_is_stopped():
    output = Collect()
    source = FakeSource([10]*50)
    listen(FakeLive(), source, [output], shouldStop=lambda: len(output.events) == 3)
    assert output.events[-1] == ("noteOff", 61) and len(output.events) == 4
    assert source.state[-1] == "stop"


def test_microphone_is_closed_when_there_is_a_problem():
    source = FakeSource([10])
    source.blocks.append(RuntimeError("the audio input has stopped"))
    with pytest.raises(RuntimeError):
        listen(FakeLive(), source, [Collect()])
    assert source.state[-1] == "stop"


def test_slow_computer_is_reported_once():
    late = []
    listen(FakeLive(), FakeSource([10, 250, 300, 10]), [Collect()], onLate=late.append)
    assert late == [2.5]


@pytest.mark.parametrize("levels, expected", [
    ([0]*50, 1),                    # reported once
    ([3e-5]*50, 1),                 # the last bit of 16 bit audio
    ([1e-3]*50, 0),                 # a quiet room
    ([0]*20+[0.1]*30, 0),           # it takes some time to begin
    ([0.1]*5+[0]*50, 0)])           # nobody plays
def test_muted_microphone_is_reported(levels, expected):
    source = FakeSource([])
    source.blocks = [np.full((10, 1), level, np.float32) for level in levels]
    muted = []
    listen(FakeLive(), source, [Collect()], onMuted=lambda: muted.append(1))
    assert len(muted) == expected


def run(*args, **options):
    return subprocess.run([sys.executable, "-W", "ignore", "-m", "transkun.transcribeLive", *map(str, args)], cwd=ROOT,
                          stdin=subprocess.DEVNULL, capture_output=True, text=True, encoding="utf8", errors="replace",
                          timeout=120, **options)


def test_problems_are_explained(tmp_path):
    result = run("--out", tmp_path/"missing"/"song.mid")
    assert result.returncode == 1 and result.stdout == ""
    assert "the output folder does not exist" in result.stderr and "Traceback" not in result.stderr


@pytest.mark.parametrize("missing, args, message", [
    ("sounddevice", [], "requires sounddevice, install it with: pip3 install transkun[live]"),
    ("rtmidi,pygame", ["--midiOut", "x"], "requires python-rtmidi or pygame-ce, install it with")])
def test_missing_packages_are_explained(missing, args, message, tmp_path):
    # packages that can not be imported, found before the real ones
    for name in missing.split(","):
        (tmp_path/(name+".py")).write_text("raise ImportError('not installed')")
    environment = dict(os.environ, PYTHONPATH=str(tmp_path))
    result = run(*args, env=environment)
    assert result.returncode == 1 and result.stdout == ""
    assert message in result.stderr and "Traceback" not in result.stderr


def writeSound(path, seconds=2.5):
    """ a few notes that fade out """
    import wave
    t = np.arange(int(seconds*FS))/FS
    sound = sum(np.where(t >= start, np.sin(2*np.pi*440*2**((pitch-69)/12)*k*(t-start))*np.exp(-3*(t-start)), 0)/k**1.5
                for start, pitch in ((0.3, 60), (0.8, 64), (1.3, 67)) for k in range(1, 7))
    with wave.open(str(path), "wb") as f:
        f.setnchannels(1), f.setsampwidth(2), f.setframerate(FS)
        f.writeframes(np.int16(sound/np.abs(sound).max()*10000).tobytes())


def test_whole_command(tmp_path):
    sound, midi = tmp_path/"sound.wav", tmp_path/"live.mid"
    writeSound(sound)
    result = run("--input", sound, "--out", midi)
    assert result.returncode == 0, result.stderr

    events = [json.loads(line) for line in result.stdout.splitlines()]
    assert events[0] == {"type": "begin", "time": 0.0}
    assert events[-1] == {"type": "end", "time": 2.5}
    started = [(e["pitch"], round(e["time"], 1)) for e in events if e["type"] == "noteOn"]
    assert {(60, 0.3), (64, 0.8), (67, 1.3)} <= set(started)
    held = set()
    for e in events[1:-1]:
        if e["type"].startswith("note"):
            assert (e["type"] == "noteOff") == (e["pitch"] in held)
            held ^= {e["pitch"]}
    assert not held

    # the final file is the one of the normal command
    subprocess.run([sys.executable, "-W", "ignore", "-m", "transkun.transcribe", sound, tmp_path/"normal.mid"], cwd=ROOT,
                   check=True, capture_output=True)
    assert midi.read_bytes() == (tmp_path/"normal.mid").read_bytes()


def startCommand(sound, *args):
    process = subprocess.Popen([sys.executable, "-W", "ignore", "-m", "transkun.transcribeLive", "--input", sound, "--quiet", *args],
                               cwd=ROOT, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    assert json.loads(process.stdout.readline())["type"] == "begin"
    return process


def test_another_program_can_stop_it(tmp_path):
    writeSound(tmp_path/"sound.wav", seconds=60)
    process = startCommand(tmp_path/"sound.wav")
    process.stdout.readline()
    begin = time.time()
    out, err = process.communicate("\n", timeout=60)
    assert time.time()-begin < 10
    assert process.returncode == 0 and err == ""
    assert json.loads(out.splitlines()[-1])["type"] == "end"


def test_it_stops_when_nobody_reads_the_notes_anymore(tmp_path):
    writeSound(tmp_path/"sound.wav", seconds=60)
    process = startCommand(tmp_path/"sound.wav")
    process.stdout.close()
    begin = time.time()
    err = process.stderr.read()
    assert process.wait(timeout=60) == 0, err
    assert time.time()-begin < 15
    assert "Traceback" not in err and "Exception" not in err


def test_example_program(tmp_path):
    sys.path.insert(0, str(ROOT/"tools"))
    from show_live import Keyboard
    keyboard = Keyboard()
    drawn = []
    for events in ([dict(type="begin", time=0.0)], [dict(type="noteOn", time=0.1, pitch=21, velocity=50)],
                   [dict(type="noteOn", time=0.2, pitch=24, velocity=50), dict(type="noteOff", time=0.2, pitch=24)],
                   [dict(type="pedalOn", time=0.3, pedal="sustain"), dict(type="pedalOn", time=0.3, pedal="soft")],
                   [dict(type="noteOff", time=0.4, pitch=21), dict(type="pedalOff", time=0.4, pedal="sustain")],
                   [dict(type="end", time=0.5)]):
        for event in events:
            keyboard.receive(event)
        drawn.append(keyboard.draw())
    assert drawn == ["", "#", "|  #", "|"+" "*87+" P", "", ""]

    writeSound(tmp_path/"sound.wav")
    result = subprocess.run([sys.executable, "-W", "ignore", ROOT/"tools"/"show_live.py", "--input", tmp_path/"sound.wav", "--quiet"],
                            cwd=ROOT, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stderr
    lines = result.stdout.split("\n")
    # 2.5 s of sound, and the three notes in their columns
    assert 20 <= len(lines) <= 40
    for pitch in (60, 64, 67):
        assert any(line[pitch-21:pitch-20] == "#" for line in lines), pitch
