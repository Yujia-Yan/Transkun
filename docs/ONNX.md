# Using the model without PyTorch

The model can be exported to [ONNX](https://onnx.ai), and used from any language that has an ONNX runtime.

```bash
pip3 install -e ".[onnx]"
python3 -m transkun.exportOnnx exported
```

`--weight` and `--conf` select another checkpoint than the one shipped with the code.

[tools/transcribe_onnx.py](../tools/transcribe_onnx.py) is a complete transcription with numpy and ONNX Runtime only. It follows the steps below, and gives the same events as `transkun`:

```bash
python3 tools/transcribe_onnx.py exported input.mp3 output.mid
```

## Files

| File | Content |
|---|---|
| `network.onnx` | From the features of a segment to the vectors that give the score of any interval (opset 18) |
| `attributes.onnx` | From the features at both ends of an interval to its velocity and exact times (opset 18) |
| `windows.f32` | The analysis windows, `[6, 4096]` |
| `melFilters.f32` | The mel filters, `[2049, 229]` |
| `parameters.json` | The parameters used below, and the shapes of the two previous files |

The `.f32` files contain little-endian 32 bit floats, with the last dimension contiguous.

| Network | Input | Outputs |
|---|---|---|
| `network` | `features` `[1, 691, 229, 6]`: frame, mel filter, window | `ctx`, `q`, `k` `[90, 691, 256]` and `diag` `[90, 691]`: pitch, frame |
| `attributes` | `ctx` `[nEvent, 2, 256]`: the values of `ctx` at the first and at the last frame of each interval | `velocity` `[nEvent]`, `refinement` and `presence` `[nEvent, 2]`: onset, offset |

These sizes are those of the checkpoint shipped with the code.

## Steps

### 1. Cut the audio into segments

The audio has a sampling rate of 44100 Hz (`fs`), mono or stereo. Add 8 s of silence before it, which is `segmentSizeInSecond - segmentHopSizeInSecond`, then take segments of 16 s. A segment starts every 353280 samples, which is 8 s rounded up to a multiple of `hopSize`. Fill the last segments with silence. The segments that start after the end of the audio are not needed.

The segments have to last 16 s. The model has been trained with this duration, and misses many notes when it receives less.

### 2. Compute the features

1. Frame `i` has 4096 samples and is centered on the sample `1024*i` of the segment, with silence outside of the segment. There are 691 frames.
2. Subtract the mean of all the values of all the frames and channels, and divide by their standard deviation.
3. For each window: multiply the frames by the window, compute the Fourier transform and multiply it by `1/sqrt(4096)`. The power is the sum of the squares of the real and imaginary parts. Take the mean of the channels, then multiply by the mel filters.
4. With `eps` = `logEps`, the feature is `(log(x+eps) - log(eps)) / -log(eps)`.

### 3. Decode the intervals

Each of the 90 tracks is a pitch of `pitches`, and is decoded independently. The score of an interval is:

- `(end-begin) * <q[end], k[begin]>` when it starts and ends on different frames
- `diag[frame]` when it is a single frame

The result is the set of intervals with the highest total score. Two intervals of a track may share a frame, where one ends and the next one starts, but do not overlap otherwise. It is found from the last frame to the first one:

```
best[last] = max(diag[last], 0)
best[t] = max(best[t+1], max over end>t of (score(t, end) + best[end])) + max(diag[t], 0)
```

Keep the `end` that gives the maximum for each `t`, or nothing when `best[t+1]` is at least as good, then read the intervals from the first frame of the track. The first frame is 344 for the first segment, and is given by step 5 for the next ones.

### 4. Compute the events

Run `attributes` on all the intervals. A frame lasts `1024/44100` s.

- the onset is `begin + refinement[0]` frames, and the offset is `end + refinement[1]` frames. An event does not start before the end of the previous one of its track
- `velocity` is the MIDI velocity
- the event has an onset if `begin > 0` or `presence[0] > 0`. Otherwise, it started before the segment
- the event has an offset if `end < 689` or `presence[1] > 0`. Otherwise, it continues after the segment

The pitches below zero are pedals: `-64` is the sustain pedal, and `-67` is the soft pedal.

### 5. Join the segments

In the next segment, a track is decoded from the last frame of its last event that has an offset, minus 345 frames which is the distance between two segments, or from 0 if this is negative or if there is no such event.

The incomplete events are joined with those of the next segment. The rules are in [transkun/Stitching.py](../transkun/Stitching.py), which only uses the standard library.

Finally, an event ends at the latest when the next one of the same pitch starts.
