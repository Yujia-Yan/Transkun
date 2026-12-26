# Results of the December 2026 update

This page compares Transkun before and after the update contributed by [leo-grnd](https://github.com/leo-grnd). "Before" is the version of November 2024 (commit `c5cb837`). The model and its weights are the same in both versions, only the code around them is different.

| | Before | After |
|---|---|---|
| Time for a piece of 5 minutes, on a laptop CPU | 79.8 s | **50.0 s** (1.6 times faster) |
| Peak memory for this piece | 1.57 GB | **1.06 GB** (a third less) |
| Notes | | identical in the 10 pieces |
| Sustain pedal, mean F1 of 10 pieces | 80.25 | **80.35** |

## Conditions

- **Pieces:** from the [Saarland Music Data](https://www.audiolabs-erlangen.de/resources/MIR/SMD/midi), recorded on a Disklavier, which gives the exact notes that have been played. The speed is measured on two of them: the prelude of Bach's BWV 849 (2 min 37 s), and Ravel's Jeux d'eau (5 min 17 s), which has many notes and long pedals. The accuracy is measured on 10 pieces.
- **Computer:** laptop with an Intel Core Ultra 5 135H (14 cores), 16 GB of memory, on mains power. Windows 11, Python 3.14, PyTorch 2.15 for CPU, 14 threads.
- **Method:** both versions transcribe the same samples with the same script, [tools/benchmark.py](tools/benchmark.py). They take turns, three times each. The time for loading the model is not included. The command `transkun` of the previous version does not start with this version of Python, so its code is called directly.

## Speed

![Time to transcribe a piece, before and after](assets/results.svg)

| | Bach, before | Bach, after | Ravel, before | Ravel, after |
|---|---|---|---|---|
| Neural network | 27.6 s | 21.9 s | 54.1 s | 42.5 s |
| Scoring and decoding | 10.7 s | 3.0 s | 21.9 s | 6.1 s |
| Mel spectrogram | 1.7 s | 0.7 s | 3.8 s | 1.3 s |
| **Total, fastest run** | **40.1 s** | **25.5 s** | **79.8 s** | **50.0 s** |
| All runs | 41.3, 40.1, 40.3 s | 26.9, 25.7, 25.5 s | 79.8, 80.1, 81.3 s | 50.3, 50.0, 51.1 s |
| Speedup | | **1.57** | | **1.60** |
| Peak memory | 1.42 GB | **0.96 GB** | 1.57 GB | **1.06 GB** |

Where the time is saved:

- **Scoring and decoding, 3.6 times faster.** The scores of all possible intervals were stored in a table of 172 MB for each segment of 16 s, which was copied several times. They are now computed by small blocks. This also saves most of the memory.
- **Neural network, 1.3 times faster.** The attention used the generic implementation of PyTorch instead of the fast one for CPU. The position embeddings were computed again for each segment, and the last segment often contained only silence.
- **Mel spectrogram, 2.6 to 2.9 times faster.** Only a third of the frequencies are used by the model, the other ones are now left out.

## Accuracy

These are F1 scores in %, computed by [tools/score.py](tools/score.py). An onset is correct within 50 ms. A single value means that it is the same before and after.

| | Note onset | Note onset + offset | Sustain pedal onset | Sustain pedal onset + offset |
|---|---|---|---|---|
| Bach, BWV 849 (prelude) | 99.72 | 90.30 | 65.67 | 61.19 |
| Bartók, Sz. 80 (2nd movement) | 98.70 | 54.00 | 86.43 | 72.86 |
| Beethoven, Op. 31 No. 2 (1st movement) | 87.64 | 76.96 | 74.43 → **74.74** | 70.20 → **70.50** |
| Brahms, Op. 10 No. 2 | 98.76 | 69.96 | 89.01 | 85.79 |
| Chopin, Op. 10 No. 4 | 99.13 | 87.71 | 78.99 | 74.79 |
| Chopin, Op. 28 No. 15 | 99.03 | 62.48 | 58.02 | 55.98 |
| Mozart, KV 398 | 99.67 | 90.79 | 73.98 | 64.63 |
| Rachmaninoff, Op. 36 (2nd movement) | 98.08 | 50.17 | 90.29 → **90.58** | 86.61 → **86.91** |
| Ravel, Jeux d'eau | 98.35 | 69.74 | 91.82 → **92.16** | 84.91 → **85.27** |
| Scriabin, Op. 8 No. 8 | 99.20 | 57.02 | 93.89 | 89.68 |
| **Mean** | 97.83 | 70.91 | 80.25 → **80.35** | 74.66 → **74.76** |

- **The notes are the same.** The update does not improve them, and does not degrade them: in these 10 pieces, all the notes are identical, with their velocities. In 14 other recordings, a single note is different: it used to end 5 seconds too late.
- **The sustain pedal is better in 3 pieces, and is the same in the other ones.** A pedal held over several segments could end too late, and then be erased by the next press. The mean changes little because it is rare in these pieces. It matters more in music with very long pedals.
- **The soft pedal is better in 4 pieces, and worse in one.** The F1 of its activation gains 1 to 9 points in the first ones, and loses 15 points in the piece of Bartók, where it is only pressed once.

These scores should not be compared with the [model cards](README.md#model-cards): there are 10 pieces instead of 50, and they come from MP3 files instead of the original recordings.

## Live mode

`transkunLive` transcribes the music while it is being played, see [docs/LIVE.md](docs/LIVE.md). It is compared here with the normal mode, which receives the whole recording.

![Note onset F1 of the live and normal modes in several conditions](assets/live.svg)

### Studio recordings

The live mode receives the sound at the speed of the music, and never what follows. For each piece, 24 s are scored, after 16 s that are only played. The first value is the one of the live mode, the second one is the one of the normal mode for the same 24 s. The delay is the time between the moment when a note starts or ends and the moment when it is given, with the computing time. Half of the notes are given earlier, half of them later.

| | Note onset | + offset | + velocity | Sustain pedal onset | Delay, start | Delay, end |
|---|---|---|---|---|---|---|
| Bach, BWV 849 (prelude) | 99.1 / 99.6 | 86.7 / 94.3 | 83.2 / 93.4 | 50.0 / 50.0 | 0.38 s | 0.44 s |
| Bartók, Sz. 80 (2nd movement) | 96.9 / 98.5 | 52.3 / 51.5 | 47.7 / 50.0 | 82.4 / 72.7 | 0.41 s | 0.80 s |
| Beethoven, Op. 31 No. 2 (1st movement) | 99.5 / 99.5 | 88.9 / 91.3 | 78.7 / 89.9 | 86.2 / 86.7 | 0.40 s | 0.46 s |
| Brahms, Op. 10 No. 2 | 98.2 / 99.4 | 41.9 / 49.7 | 39.5 / 47.3 | 84.2 / 94.7 | 0.40 s | 0.88 s |
| Chopin, Op. 10 No. 4 | 99.0 / 99.2 | 83.6 / 84.2 | 79.0 / 83.0 | 69.1 / 67.9 | 0.40 s | 0.47 s |
| Chopin, Op. 28 No. 15 | 100.0 / 100.0 | 70.6 / 71.6 | 49.5 / 64.2 | 50.0 / 76.9 | 0.38 s | 0.79 s |
| Mozart, KV 398 | 99.8 / 99.8 | 95.0 / 96.2 | 90.9 / 94.6 | 80.0 / 66.7 | 0.39 s | 0.41 s |
| Rachmaninoff, Op. 36 (2nd movement) | 99.2 / 99.2 | 47.2 / 56.9 | 42.3 / 53.7 | 100.0 / 77.8 | 0.40 s | 0.90 s |
| Ravel, Jeux d'eau | 97.1 / 98.0 | 67.4 / 63.5 | 59.7 / 59.9 | 90.9 / 100.0 | 0.39 s | 0.61 s |
| Scriabin, Op. 8 No. 8 | 99.6 / 99.6 | 53.5 / 56.4 | 43.2 / 52.0 | 85.7 / 90.9 | 0.39 s | 0.69 s |
| **Mean** | **98.8** / 99.3 | **68.7** / 71.6 | **61.4** / 68.8 | **77.8** / 78.4 | **0.39 s** | **0.52 s** |

- **The starts of the notes are nearly the same.** 95% of them are given within 0.57 s, and almost no note is invented.
- **The ends are less accurate, and slower in some pieces.** 95% of them are given within 1.0 s, and the longest delay is 3.1 s. The pieces with a lot of pedal are the most difficult ones, because the sound continues after the key is released.
- **The velocities are less accurate.** They are given with the start of the note, when only 0.1 to 0.3 s of it has been heard.
- **The first seconds are worse.** The network needs some music to know the sound of the piano and how loud it is. When these 24 s are scored without playing anything before, the three first scores are 98.7, 65.6 and 56.1.
- **Computing everything again each time would be better**, but takes 1.2 s for each reading: 99.2, 71.3 and 66.9, also without anything before. The live mode works this way on the other devices than the CPU, which has not been tested.

### Other conditions

Only the starts of the notes can be compared in the recordings of the rooms, whose reference has no pedal.

| Note onset F1 | Live | Normal |
|---|---|---|
| Practice sessions of three amateurs, 60 s each | 99.2 | 99.6 |
| Recordings made in 8 rooms with phones, tablets and microphones | 94.9 | 96.2 |
| The best and the worst of these rooms | 98.3 and 91.2 | 98.7 and 94.6 |

The following conditions are simulated with 5 of the studio recordings, without playing anything before ([tools/conditions.py](tools/conditions.py)).

| Note onset F1 | Live | Normal |
|---|---|---|
| Nothing added | 98.9 | 99.2 |
| Hiss, fan, hum, or clicks, 20 dB below the music | 98.5 to 98.8 | 99.0 to 99.3 |
| Microphone that is too quiet, saturated, or without low and high frequencies | 98.0 to 98.9 | 98.0 to 99.2 |
| Strong echo of a large room | 97.1 | 98.8 |
| The same echo, a small microphone and a fan | 95.2 | 98.0 |
| Piano 25 cents too high | 96.3 | 98.9 |
| Piano 40 cents too low | 95.2 | 98.7 |

- **A piano that is out of tune is the weakest point** of the live mode.
- **Nothing is given when nobody plays**, with the same noises alone from -70 to -35 dB, and during pauses of 45 s.
- **It is stable.** During one hour of music with pauses, the time of a reading and the memory do not increase, and the same piece has the same score at the beginning and at the end.

## Other differences

| | Before | After |
|---|---|---|
| `transkun` on Python 3.14 | does not start | works |
| Audio formats | mp3 | all those of ffmpeg |
| Packages to install for transcribing | 15 | 8 |
| `transkunEval` with its default options | stops with an error | works |
| Training with a single process | stops with an error | works, tested on the CPU only |
| Fine-tuning from existing weights | | `--initWeights` |
| Use from Python | | `transcribeFile()` |
| Live transcription | | `transkunLive`, `LiveTranscriber` |
| Use without PyTorch | | [export to ONNX](docs/ONNX.md), with the same events |
| Automatic tests | none | 289 |

## What has not been measured

- CUDA and the other devices. The faster decoding and attention are only used on the CPU.
- The accuracy of the live mode with an acoustic piano in front of a microphone. `transkunLive` has been tried with the microphone of a laptop and a piano application on a phone, but not scored. The recordings of the rooms are the closest measurement.
- Linux and macOS.
- Long trainings, and trainings with several GPUs.

## How to reproduce these results

Put the audio files and the MIDI files of the pieces in `local/scored`, with the same names. Then, from this folder:

```bash
pip3 install -e ".[test]"
git worktree add ../transkun-before c5cb837

# speed and memory
python3 tools/benchmark.py local/scored/PIECE.mp3 --package ../transkun-before . --repeat 3

# accuracy before the update
python3 tools/compare_reference.py --save --full --audio local/scored --package ../transkun-before
python3 tools/score.py

# accuracy after the update. The differences listed by the first command are those of the pedals
python3 tools/compare_reference.py --full --audio local/scored
python3 tools/score.py local/current

# live mode: the accuracy, then the delays, with nothing else running on the computer
python3 tools/benchmark_live.py local/scored
python3 tools/benchmark_live.py local/scored --realtime --warmup 16
python3 tools/benchmark_live.py local/scored --condition phone+room+fan --duration 16
```

The practice sessions are the recordings 2024-02-15_20-47-59, 2024-02-17_21-44-37 and 2024-09-02_12-45-12 of [PianoVAM](https://huggingface.co/datasets/PianoVAM/PianoVAM_v1), and the rooms are 36 recordings of [IDMT-PIANO-MM](https://zenodo.org/records/7544248).
