"""
An example of a program that uses transkunLive: the notes scroll in the terminal. Press Enter to stop.

    python3 tools/show_live.py
    python3 tools/show_live.py --input song.mp3

It accepts the options of transkunLive. Each line is a tenth of a second, and each column is a key of the piano.
# is the start of a note, | is a note that is held, and P is the sustain pedal.
"""
import json
import subprocess
import sys
import threading
import time

FIRST, LAST = 21, 108
INTERVAL = 0.1


class Keyboard:
    """ what is played at this moment """
    def __init__(self):
        self.held = set()
        self.started = set()
        self.pedal = False

    def receive(self, event):
        if event["type"] == "noteOn":
            self.held.add(event["pitch"])
            self.started.add(event["pitch"])
        elif event["type"] == "noteOff":
            self.held.discard(event["pitch"])
        elif event["type"] in ("pedalOn", "pedalOff") and event["pedal"] == "sustain":
            self.pedal = event["type"] == "pedalOn"

    def draw(self):
        """ one line of the drawing. A short note is always shown, even if it is already finished """
        keys = "".join("#" if pitch in self.started else "|" if pitch in self.held else " "
                       for pitch in range(FIRST, LAST+1))
        self.started.clear()
        return (keys+(" P" if self.pedal else "")).rstrip()


def main():
    # it writes one event on each line of its standard output, and stops when it receives a line
    process = subprocess.Popen([sys.executable, "-m", "transkun.transcribeLive", *sys.argv[1:]],
                               stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)

    def stop():
        if sys.stdin.readline():
            process.stdin.write("\n")
            process.stdin.flush()

    threading.Thread(target=stop, daemon=True).start()

    keyboard = Keyboard()
    lock = threading.Lock()
    finished = threading.Event()

    def show():
        while not finished.wait(INTERVAL):
            with lock:
                print(keyboard.draw(), flush=True)

    for line in process.stdout:
        event = json.loads(line)
        if event["type"] == "begin":
            # the model is loaded, and the microphone is open
            threading.Thread(target=show, daemon=True).start()
        with lock:
            keyboard.receive(event)

    finished.set()
    sys.exit(process.wait())


if __name__ == "__main__":
    main()
