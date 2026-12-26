# Transcribing a live performance

`transkunLive` listens to a piano and gives each note about 0.4 s after it is played.

```bash
pip3 install "transkun[live]"
transkunLive
```

It writes one line of JSON for each event on its standard output, so that a program in any language can use them:

```json
{"type": "begin", "time": 0.0}
{"type": "noteOn", "time": 0.022, "pitch": 53, "velocity": 64}
{"type": "noteOff", "time": 0.215, "pitch": 53}
{"type": "pedalOn", "time": 7.476, "pedal": "sustain"}
```

Press Enter or Ctrl+C to stop.

## Options

| Option | |
|---|---|
| `--listDevices` | Show the audio inputs and the MIDI outputs of the computer |
| `--inputDevice NAME` | Listen to another audio input, given by its number or a part of its name |
| `--input FILE` | Play an audio file as if it were live, without a microphone |
| `--midiOut PORT` | Also send the notes to a MIDI output, given by its name or a part of it |
| `--out FILE` | At the end, transcribe everything that has been heard again into a MIDI file. It is the same as the one of the command `transkun`, which is more accurate than the live mode |
| `--quiet` | Only show the problems on the standard error |

`--weight`, `--conf` and `--device` are the ones of the command `transkun`.

## Events

| `type` | Other values | |
|---|---|---|
| `begin` | `time`: always 0 | The model is loaded, and the microphone is open |
| `noteOn` | `time`, `pitch`, `velocity` | `pitch` and `velocity` are the ones of MIDI |
| `noteOff` | `time`, `pitch` | |
| `pedalOn`, `pedalOff` | `time`, `pedal` | `pedal` is `sustain` or `soft` |
| `end` | `time`: the duration | The last event |

- `time` is the moment at which the event has been played, in seconds since `begin`. It is always earlier than the moment at which the line is written. To show or play the music with its exact rhythm, add a constant delay, for example 0.7 s, to `time`.
- An event is never changed or removed afterwards.
- Every `noteOn` is followed by a `noteOff` of the same pitch before another `noteOn` of this pitch, and before `end`.

## Using it from another program

Start the command, read its standard output line by line, and write a line on its standard input to stop it. It also stops when its output is closed. In Python:

```python
import json
import subprocess

process = subprocess.Popen(["transkunLive", "--quiet"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)

for line in process.stdout:
    event = json.loads(line)
    print(event)
    if event["time"] > 30:
        process.stdin.write("\n")
        process.stdin.flush()
```

[tools/show_live.py](../tools/show_live.py) is a complete example, where the notes scroll in the terminal:

```bash
python3 tools/show_live.py
```

On Windows PowerShell 5.1, do not send the events to another program with `|`: it waits for the end of the first program.

## Sending the notes to a synthesizer or a music software

With `--midiOut`, the notes are sent to a MIDI port as soon as they are known. The software has to listen to this port. On Windows, a virtual port has to be created first, for example with [loopMIDI](https://www.tobias-erichsen.de/software/loopmidi.html). On macOS, the IAC driver of the system does the same.

```bash
transkunLive --midiOut loopMIDI
```

## Using it from Python

`LiveTranscriber` receives the samples from any source, and returns the new events:

```python
from transkun.transcribe import loadModel, readAudio
from transkun.Live import LiveTranscriber

live = LiveTranscriber(loadModel())

# here a file with a sampling rate of 44100 Hz, which is live.fs
fs, samples = readAudio("input.wav")

for begin in range(0, len(samples), fs//5):
    for event in live.feed(samples[begin:begin+fs//5]):
        print(event.type, event.time, event.pitch, event.velocity)

for event in live.stop():
    print(event.type, event.time, event.pitch, event.velocity)
```

`feed()` takes about as much time as the network needs, 0.2 s on a laptop, so the sound has to be recorded in another thread. As in the rest of the code, a negative pitch is a pedal: -64 is the sustain pedal, -67 is the soft pedal.

## Accuracy and delay

The start of the notes is nearly as good as in the normal mode. Their ends, their velocities and the first seconds of the music are less accurate. All the measurements are in [Results.md](../Results.md#live-mode).

The delay depends on the computer. A new reading begins when the previous one is finished, so a slower computer gives the same notes later:

| Threads of the processor (Intel Core Ultra 5 135H) | 1 | 2 | 4 | 14 |
|---|---|---|---|---|
| Time of a reading | 0.74 s | 0.34 s | 0.22 s | 0.18 s |
| Delay of the start of a note | 1.2 s | 0.6 s | 0.5 s | 0.4 s |

It uses these threads all the time, and 1 to 1.7 GB of memory.

## When something is wrong

- **"the audio input only gives silence"**: the microphone is muted, or a noise canceling made for calls removes the piano, because it only keeps the voices. On Windows, `transkunLive` asks for the sound without it. If it is not enough, turn it off in the settings of the microphone or in the software of the computer, or choose another input.
- **Notes are missing**: put the microphone closer to the piano. A piano that is out of tune is also harder.
- **"this computer is too slow"**: close the other programs. On a laptop, plug in the power supply.
- **PortAudio was not found**, on Linux: `sudo apt install libportaudio2`.

## How it works

The network reads 16 s of music at a time, and has been trained to know what follows each note. Three things make it possible to use it live, without training it again:

1. **Silence replaces what has not been played yet.** The network needs the 88 time slots of its window. With 4 s of music alone, it misses half of the notes. When the other slots contain silence, it finds them.
2. **Only the last 2 s are computed again.** The keys and the values of the attention are kept for the other slots, and the search for the best notes continues from the previous reading. A reading takes 0.18 s instead of 1.2 s. Another window begins every 8 s, and is prepared in advance.
3. **An event is sent when it is certain.** The network often believes that a note is finished, because it hears nothing after it. The difference between the scores of the two solutions tells whether it is true. The same is done for the notes that could be overtones.

The code is in [Live.py](../transkun/Live.py) for the events, [LiveReader.py](../transkun/LiveReader.py) for the network, and [transcribeLive.py](../transkun/transcribeLive.py) for the command.
