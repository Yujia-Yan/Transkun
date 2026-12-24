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
| Use without PyTorch | | [export to ONNX](docs/ONNX.md), with the same events |
| Automatic tests | none | 147 |

## What has not been measured

- CUDA and the other devices. The faster decoding and attention are only used on the CPU.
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
```
