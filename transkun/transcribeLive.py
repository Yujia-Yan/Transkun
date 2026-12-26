"""
Transcribe a piano while it is being played, from a microphone: the command transkunLive.

The notes are written on the standard output, one line of JSON for each event, so that any program can read them.
Everything that is meant for a person goes to the standard error.
"""
import argparse
import json
import os
import queue
import signal
import sys
import threading
import time

import numpy as np
from tqdm import tqdm

from .Data import writeMidi
from .Live import LiveTranscriber
from .transcribe import defaultConf, defaultWeight, loadModel, readAudio, transcribeAudio

PEDALS = {-64: "sustain", -67: "soft"}

INSTALL = "install it with: pip3 install transkun[live]"

# a microphone always gives some noise, unless it is muted: the highest peak (-80 dB), and for how long (s)
MUTED_PEAK = 1e-4
MUTED_DURATION = 3


class Microphone:
    """
    An audio input. A source of sound has these functions:
        start() -- the time 0 of the events
        read() -- the samples since the last call, with shape [nSample, nChannel]. It waits for a short time when
                  there are none, and returns None when the sound is finished
        stop()
    """
    def __init__(self, fs, device = None):
        """
        fs -- the sampling rate of the samples that are returned
        device -- the number of the input, or a part of its name. DEFAULT: the one of the system
        """
        self.fs = fs
        self.blocks = queue.Queue()
        self.stream = None
        self.resampler = None

        sd = importSoundDevice()
        problem = None
        for number, settings in [(i, s) for i in findInputs(sd, device) for s in inputSettings(sd, i)]:
            try:
                self._open(sd, number, settings)
                break
            except sd.PortAudioError as e:
                problem = problem or e
        else:
            raise RuntimeError("cannot open the audio input: {}".format(problem))

    def _open(self, sd, number, settings):
        info = sd.query_devices(number)
        nChannel = min(2, info["max_input_channels"])

        # not all the inputs accept any sampling rate
        rate = self.fs
        try:
            sd.check_input_settings(number, nChannel, "float32", settings, rate)
        except sd.PortAudioError:
            rate = info["default_samplerate"]

        self.stream = sd.InputStream(rate, device = number, channels = nChannel, dtype = "float32", latency = "low",
                                     extra_settings = settings, callback = self._receive)
        if rate != self.fs:
            import soxr
            self.resampler = soxr.ResampleStream(rate, self.fs, nChannel, dtype = "float32")
        self.name = info["name"]

    def _receive(self, samples, nSample, timeInfo, status):
        # called by another thread. The array is used again for the next samples
        self.blocks.put(samples.copy())

    def start(self):
        self.stream.start()

    def read(self):
        blocks = []
        try:
            # without a limit, the program could not be interrupted
            blocks.append(self.blocks.get(timeout = 0.2))
            while True:
                blocks.append(self.blocks.get_nowait())
        except queue.Empty:
            pass

        if not blocks:
            if not self.stream.active:
                raise RuntimeError("the audio input has stopped")
            return np.zeros((0, 1), np.float32)

        samples = np.concatenate(blocks)
        return samples if self.resampler is None else self.resampler.resample_chunk(samples)

    def stop(self):
        self.stream.close()


class Recording:
    """ A file that is played as if it were live, see Microphone """
    def __init__(self, fs, path):
        self.fs = fs
        self.name = os.fspath(path)

        fileRate, samples = readAudio(path)
        if fileRate != fs:
            import soxr
            samples = soxr.resample(samples, fileRate, fs)
        self.samples = samples
        self.position = 0

    def start(self):
        self.begin = time.monotonic()

    def read(self):
        if self.position >= len(self.samples):
            return None

        # a sound card also gives small blocks
        wait = (self.position/self.fs+0.02)-(time.monotonic()-self.begin)
        if wait > 0:
            time.sleep(wait)

        end = min(len(self.samples), int((time.monotonic()-self.begin)*self.fs))
        result = self.samples[self.position:end]
        self.position = max(self.position, end)
        return result

    def stop(self):
        pass


class JsonLines:
    """ Write each event as a line of JSON. An output has the functions send(event) and close() """
    def __init__(self, stream):
        self.stream = stream

    def write(self, **values):
        self.stream.write(json.dumps(values)+"\n")
        # otherwise the lines would be kept until there are enough of them
        self.stream.flush()

    def send(self, event):
        values = {"type": event.type, "time": round(event.time, 3)}
        if event.pitch in PEDALS:
            values["pedal"] = PEDALS[event.pitch]
        else:
            values["pitch"] = event.pitch
        if event.velocity is not None:
            values["velocity"] = event.velocity
        self.write(**values)

    def close(self):
        pass


class MidiPort:
    """ Send each event to a MIDI port, as soon as it is known """
    def __init__(self, name):
        """ name -- the name of the port, or a part of it """
        backend, names = findMidiOutputs()
        found = [n for n in names if n == name] or [n for n in names if name.lower() in n.lower()]
        if not found:
            raise RuntimeError("no MIDI output is called {}. The ones of this computer: {}".format(
                name, ", ".join(names) or "none"))
        self.name = found[0]
        self.port = backend.open_output(self.name)

    def send(self, event):
        import mido
        isOn = event.type.endswith("On")
        if event.pitch < 0:
            message = mido.Message("control_change", control = -event.pitch, value = 127 if isOn else 0)
        elif isOn:
            message = mido.Message("note_on", note = event.pitch, velocity = min(127, max(1, event.velocity)))
        else:
            message = mido.Message("note_off", note = event.pitch)
        self.port.send(message)

    def close(self):
        # nothing must keep sounding, whatever happened
        self.port.reset()
        self.port.close()


def importSoundDevice():
    try:
        import sounddevice
        return sounddevice
    except ImportError:
        raise RuntimeError("listening to a microphone requires sounddevice, "+INSTALL) from None
    except OSError:
        raise RuntimeError("PortAudio was not found. On Debian and Ubuntu: sudo apt install libportaudio2") from None


def findInputs(sd, device = None):
    """
    returns the numbers of the audio inputs that correspond to device, the best one first. On Windows, the same
    microphone is given by several systems, and WASAPI is the one with the shortest delay
    """
    systems = sd.query_hostapis()
    fast = [i for i, system in enumerate(systems) if "WASAPI" in system["name"]]

    if device is None:
        inputs = [systems[i]["default_input_device"] for i in fast] + [sd.default.device[0]]
        inputs = [i for i in dict.fromkeys(inputs) if i >= 0]
        if not inputs:
            raise RuntimeError("no microphone was found")
        return inputs

    available = {i: d for i, d in enumerate(sd.query_devices()) if d["max_input_channels"] > 0}
    if str(device).isdigit():
        inputs = [int(device)] if int(device) in available else []
    else:
        inputs = [i for i, d in available.items() if str(device).lower() in d["name"].lower()]
        inputs.sort(key = lambda i: available[i]["hostapi"] not in fast)
    if not inputs:
        raise RuntimeError("no audio input corresponds to {}, see --listDevices".format(device))
    return inputs


def inputSettings(sd, number):
    """
    returns the settings to try for opening an audio input, the best ones first.

    Many computers have a noise canceling made for calls between the microphone and the programs: it keeps the voices
    and removes everything else, the piano as well. WASAPI can give the sound without it
    """
    if "WASAPI" not in sd.query_hostapis(sd.query_devices(number)["hostapi"])["name"]:
        return [None]

    settings = sd.WasapiSettings()
    try:
        # eStreamOptionRaw. sounddevice has no argument for this option of PortAudio
        settings._streaminfo.streamOption = 1
    except AttributeError:
        return [None]
    return [settings, None]


def findMidiOutputs():
    """ returns the module of mido that works on this computer, and the names of its MIDI outputs """
    import mido

    # pygame writes a message on the standard output otherwise
    os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

    for name in ("mido.backends.rtmidi", "mido.backends.pygame"):
        backend = mido.Backend(name)
        try:
            return backend, backend.get_output_names()
        except ImportError:
            pass
    raise RuntimeError("sending the notes to a MIDI port requires python-rtmidi or pygame-ce, "+INSTALL)


def listDevices():
    lines = ["Audio inputs, for --inputDevice:"]
    try:
        sd = importSoundDevice()
        best = (findInputs(sd) if any(d["max_input_channels"] > 0 for d in sd.query_devices()) else [None])[0]
        for i, d in enumerate(sd.query_devices()):
            if d["max_input_channels"] > 0:
                lines.append("  {:3d}  {} ({}){}".format(i, " ".join(d["name"].split()),
                                                         sd.query_hostapis(d["hostapi"])["name"],
                                                         ", used by default" if i == best else ""))
    except RuntimeError as e:
        lines.append("  "+str(e))

    lines.append("MIDI outputs, for --midiOut:")
    try:
        lines += ["  "+name for name in findMidiOutputs()[1]] or ["  none"]
    except RuntimeError as e:
        lines.append("  "+str(e))
    return lines


def listen(live, source, outputs, shouldStop = lambda: False, onSound = None, onLate = None, onMuted = None):
    """
    Send the events to the outputs until the sound is finished, or until shouldStop() is True.

    live -- a LiveTranscriber
    source -- see Microphone
    outputs -- see JsonLines
    onSound -- a function called with all the samples
    onLate -- a function called with the delay in seconds, when the computer is too slow. It is called only once
    onMuted -- a function called when the source only gives silence at the beginning
    """
    peak = 0.0
    source.start()
    try:
        while not shouldStop():
            samples = source.read()
            if samples is None:
                break
            if len(samples) == 0:
                continue

            late = len(samples)/live.fs
            if late > 1 and onLate is not None:
                onLate(late)
                onLate = None

            if onMuted is not None:
                peak = max(peak, float(np.abs(samples).max()))
                if peak > MUTED_PEAK:
                    onMuted = None
                elif live.nSample > MUTED_DURATION*live.fs:
                    onMuted()
                    onMuted = None

            if onSound is not None:
                onSound(samples)
            for event in live.feed(samples):
                for output in outputs:
                    output.send(event)
    finally:
        source.stop()

    for event in live.stop():
        for output in outputs:
            output.send(event)


def stopWithALine(stop):
    """
    Set the event stop when a line is received on the standard input. This is how a program that has started this
    one can stop it properly, on any system
    """
    def wait():
        try:
            # not sys.stdin.readline(), that can block the end of the program
            while True:
                data = os.read(sys.stdin.fileno(), 1024)
                if not data:
                    # there is no input at all
                    return
                if b"\n" in data:
                    stop.set()
                    return
        except (OSError, ValueError, AttributeError):
            pass

    threading.Thread(target = wait, daemon = True).start()


def writeWholeTranscription(path, blocks, model):
    """ the same transcription as the command transkun, for the sound that has been heard """
    audio = np.concatenate(blocks).astype(np.float32)/2**15
    with tqdm(disable = None, unit = "segment") as bar:
        def onProgress(done, total):
            bar.total = total
            bar.update(done-bar.n)
            bar.refresh()

        writeMidi(transcribeAudio(audio, model.fs, model, onProgress = onProgress)).write(path)


def main():
    parser = argparse.ArgumentParser(description = "Transcribe a piano while it is being played. The notes are written "
                                     "on the standard output, one line of JSON for each event. Press Enter or Ctrl+C to stop")
    parser.add_argument("--inputDevice", help = "the number of the audio input, or a part of its name. DEFAULT: the one of the system")
    parser.add_argument("--input", metavar = "FILE", help = "play an audio file as if it were live, instead of listening to a microphone")
    parser.add_argument("--midiOut", metavar = "PORT", help = "also send the notes to this MIDI output, given by its name or a part of it")
    parser.add_argument("--out", metavar = "FILE", help = "at the end, transcribe everything that has been heard again into this MIDI file, as accurately as the command transkun")
    parser.add_argument("--listDevices", action = "store_true", help = "show the audio inputs and the MIDI outputs of this computer")
    parser.add_argument("--quiet", action = "store_true", help = "only show the problems on the standard error")
    parser.add_argument("--weight", default = defaultWeight, help = "path to the pretrained weight")
    parser.add_argument("--conf", default = defaultConf, help = "path to the model conf")
    parser.add_argument("--device", default = "cpu", nargs = "?", help = "the device used to perform the most computations, DEFAULT: cpu")
    args = parser.parse_args()

    if args.listDevices:
        print("\n".join(listDevices()))
        return

    def say(message):
        if not args.quiet:
            print(message, file = sys.stderr, flush = True)

    def warn(message):
        print("transkunLive: "+message, file = sys.stderr, flush = True)

    # find these problems before loading the model, and before playing for a long time
    if args.out is not None and not os.path.isdir(os.path.dirname(os.path.abspath(args.out))):
        sys.exit("transkunLive: the output folder does not exist: {}".format(os.path.dirname(args.out)))

    lines = JsonLines(sys.stdout)
    outputs = [lines]
    stop = threading.Event()
    heard = []

    try:
        if args.midiOut is not None:
            outputs.append(MidiPort(args.midiOut))
        if args.input is None:
            findInputs(importSoundDevice(), args.inputDevice)
        elif not os.path.isfile(args.input):
            raise RuntimeError("audio file not found: {}".format(args.input))

        say("loading the model...")
        model = loadModel(args.weight, args.conf, args.device)
        live = LiveTranscriber(model)

        source = Recording(model.fs, args.input) if args.input else Microphone(model.fs, args.inputDevice)

        # a second Ctrl+C interrupts everything
        def onInterrupt(*_):
            stop.set()
            signal.signal(signal.SIGINT, signal.default_int_handler)

        signal.signal(signal.SIGINT, onInterrupt)
        stopWithALine(stop)

        say("listening to {}. Press Enter or Ctrl+C to stop".format(source.name))
        lines.write(type = "begin", time = 0.0)
        listen(live, source, outputs, stop.is_set,
               # 16 bits are enough, and take half of the memory
               onSound = (lambda x: heard.append(np.int16(np.clip(x*2**15, -2**15, 2**15-1)))) if args.out else None,
               onLate = lambda late: warn("this computer is too slow, the notes are {:.1f} s late".format(late)),
               onMuted = None if args.input else
                   lambda: warn("the audio input only gives silence. Check that the microphone is not muted, and that no "
                                "noise canceling removes the piano, or choose another input with --inputDevice"))
        lines.write(type = "end", time = round(live.nSample/live.fs, 3))
    except (OSError, RuntimeError) as e:
        if isinstance(e, BrokenPipeError) or sys.platform == "win32" and getattr(e, "errno", None) == 22:
            # the program that was reading the notes is closed
            sys.stdout = None
        else:
            sys.exit("transkunLive: {}".format(e))
    finally:
        for output in outputs:
            output.close()

    if args.out is not None and heard:
        say("transcribing everything that has been heard...")
        writeWholeTranscription(args.out, heard, model)
        say("written in {}".format(args.out))


if __name__ == "__main__":
    main()
