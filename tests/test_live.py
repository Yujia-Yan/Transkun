"""
The live mode, with invented readings of the music instead of the network.
"""
import math
from types import SimpleNamespace

import pytest
import torch

from transkun.Live import EventTracker, LiveTranscriber
from transkun.LiveReader import HeardNote

FS = 44100
PEDAL = -64


def note(start, end, pitch=60, hasOnset=True, hasOffset=True, velocity=70, sureStart=None, sureEnd=None):
    return HeardNote(start, end, pitch, velocity, hasOnset, hasOffset, sureStart, sureEnd)


def follow(readings, startDelay=0.05, **options):
    """
    readings: [(now, notes)]
    returns [(type, time, pitch, when it is sent)]
    """
    tracker = EventTracker(startDelay, **options)
    return [(e.type, round(e.time, 3), e.pitch, now) for now, notes in readings for e in tracker.update(notes, now)]


def test_note_is_sent_once_and_released_when_it_ends():
    readings = [(1.2, [note(1.0, 1.2, hasOffset=False)]),
                (1.4, [note(1.0, 1.4, hasOffset=False)]),
                (1.6, [note(1.0, 1.5)]),
                (1.8, [note(1.0, 1.5)]),
                (2.0, [note(1.0, 1.5)])]
    assert follow(readings) == [("noteOn", 1.0, 60, 1.2), ("noteOff", 1.5, 60, 1.8)]


def test_velocity_is_given_for_notes_and_not_for_pedals():
    events = EventTracker().update([note(1.0, 1.5, velocity=43), note(1.0, 1.5, PEDAL)], 1.2)
    assert [(e.type, e.pitch, e.velocity) for e in events] == [("pedalOn", PEDAL, None), ("noteOn", 60, 43)]


def test_false_end_that_moves_with_the_present_is_not_sent():
    # what the model gives for a note that is still held: it always looks finished a moment ago
    readings = [(now, [note(1.0, now-0.06)]) for now in (1.2, 1.4, 1.6, 1.8, 2.0)]
    assert follow(readings) == [("noteOn", 1.0, 60, 1.2)]


def test_end_is_sent_as_soon_as_it_is_certain():
    start = (1.2, [note(1.0, 1.2, hasOffset=False, sureEnd=0)])

    def finished(sureEnds):
        return follow([start]+[(now, [note(1.0, 1.5, sureEnd=sure)]) for now, sure in zip((1.62, 1.8, 2.0, 2.2), sureEnds)])[1:]

    assert finished([9, 9, 9, 9]) == [("noteOff", 1.5, 60, 1.62)]
    assert finished([2, 2, 2, 2]) == [("noteOff", 1.5, 60, 2.2)]
    # it becomes certain
    assert finished([2, 2, 9, 9]) == [("noteOff", 1.5, 60, 2.0)]
    # not known
    assert finished([None]*4) == [("noteOff", 1.5, 60, 1.8)]


def test_certain_end_is_not_sent_immediately():
    readings = [(1.2, [note(1.0, 1.2, hasOffset=False, sureEnd=0)]), (1.55, [note(1.0, 1.5, sureEnd=9)]),
                (1.7, [note(1.0, 1.52, sureEnd=9)])]
    assert follow(readings)[1:] == [("noteOff", 1.52, 60, 1.7)]


def test_note_that_is_not_finished_is_never_released_by_the_certainty():
    readings = [(now, [note(1.0, now, hasOffset=False, sureEnd=9)]) for now in (1.2, 2.0, 5.0)]
    assert [e[0] for e in follow(readings)] == ["noteOn"]


def test_doubtful_start_waits():
    def started(sureStarts, pitch=60):
        return follow([(now, [note(1.0, now, pitch, hasOffset=False, sureStart=sure)] if sure is not None else [])
                       for now, sure in zip((1.2, 1.4, 1.6, 1.9, 2.0), sureStarts)])

    assert started([3, 3, 3, 3, 3]) == [("noteOn", 1.0, 60, 1.2)]
    # it becomes certain, or it is still there after some time
    assert started([0.5, 0.5, 2, 2, 2]) == [("noteOn", 1.0, 60, 1.6)]
    assert started([0.5, 0.5, 0.5, 0.5, 0.5]) == [("noteOn", 1.0, 60, 1.9)]
    # an overtone that is not heard as a note anymore
    assert started([0.5, 0.5, None, None, None]) == []
    # a pedal does not wait
    assert started([0.5]*5, PEDAL) == [("pedalOn", 1.0, PEDAL, 1.2)]


def test_doubtful_start_is_sent_at_the_end():
    events = EventTracker().update([note(1.0, 1.2, sureStart=0.1, sureEnd=0.1)], 1.2, final=True)
    assert [e.type for e in events] == ["noteOn", "noteOff"]


def test_start_that_is_too_recent_waits_for_the_next_reading():
    readings = [(1.02, [note(1.0, 1.02, hasOffset=False)]), (1.2, [note(1.01, 1.2, hasOffset=False)])]
    assert follow(readings) == [("noteOn", 1.01, 60, 1.2)]


def test_same_note_with_a_slightly_different_start_is_not_repeated():
    readings = [(1.2, [note(1.0, 1.2, hasOffset=False)]), (1.4, [note(1.04, 1.4, hasOffset=False)]),
                (1.6, [note(0.97, 1.6, hasOffset=False)])]
    assert [e[0] for e in follow(readings)] == ["noteOn"]


def test_repeated_note_is_released_before_it_is_played_again():
    readings = [(1.2, [note(1.0, 1.2, hasOffset=False)]),
                (1.4, [note(1.0, 1.28), note(1.3, 1.4, hasOffset=False)]),
                (2.0, [note(1.0, 1.28), note(1.3, 1.6)])]
    assert follow(readings) == [("noteOn", 1.0, 60, 1.2), ("noteOff", 1.28, 60, 1.4), ("noteOn", 1.3, 60, 1.4),
                                ("noteOff", 1.6, 60, 2.0)]


def test_previous_note_that_ends_where_the_next_one_starts_does_not_release_it():
    # the times are refined separately, so the first note can seem to end just after the second one starts
    readings = [(1.4, [note(1.0, 1.31), note(1.3, 1.4, hasOffset=False)]),
                (1.7, [note(1.0, 1.31), note(1.3, 1.7, hasOffset=False)])]
    assert [e[:2] for e in follow(readings)] == [("noteOn", 1.0), ("noteOff", 1.3), ("noteOn", 1.3)]


def test_short_notes_of_one_reading_are_all_sent():
    readings = [(2.0, [note(1.2, 1.3), note(1.4, 1.5), note(1.6, 1.7)])]
    assert [e[:2] for e in follow(readings)] == [("noteOn", 1.2), ("noteOff", 1.3), ("noteOn", 1.4),
                                                 ("noteOff", 1.5), ("noteOn", 1.6), ("noteOff", 1.7)]


def test_note_longer_than_the_window_is_held():
    # its start is not visible anymore: the reading begins at the start of the window, without onset
    readings = [(1.2, [note(1.0, 1.2, hasOffset=False)])]
    readings += [(now, [note(now-16, now, hasOnset=False, hasOffset=False)]) for now in (18.0, 19.0)]
    readings += [(20.0, [note(4.0, 19.5, hasOnset=False)])]
    assert follow(readings) == [("noteOn", 1.0, 60, 1.2), ("noteOff", 19.5, 60, 20.0)]


def test_note_without_start_is_not_sent():
    # it was already held at the beginning
    assert follow([(1.0, [note(0.0, 1.0, hasOnset=False, hasOffset=False)])]) == []


def test_note_that_is_not_found_anymore_is_released():
    readings = [(1.2, [note(1.0, 1.2, hasOffset=False)]), (1.5, []), (1.7, [])]
    assert follow(readings) == [("noteOn", 1.0, 60, 1.2), ("noteOff", 1.2, 60, 1.7)]


def test_note_missing_from_one_reading_is_kept():
    readings = [(1.2, [note(1.0, 1.2, hasOffset=False)]), (1.4, []), (1.6, [note(1.0, 1.6, hasOffset=False)])]
    assert [e[0] for e in follow(readings)] == ["noteOn"]


def test_note_found_too_late_is_left_out():
    readings = [(3.0, []), (3.2, [note(1.0, 1.5), note(2.5, 3.2, hasOffset=False)])]
    assert follow(readings) == [("noteOn", 2.5, 60, 3.2)]


def test_nothing_is_left_out_when_the_updates_are_rare():
    # 3 s without update: the notes played meanwhile are late, but this is their first reading
    readings = [(3.0, []), (6.0, [note(3.2, 3.5), note(5.0, 5.5)])]
    assert [e[1] for e in follow(readings) if e[0] == "noteOn"] == [3.2, 5.0]


def test_note_read_again_as_two_notes_is_not_repeated():
    # the pedal has been released at 1.8, then the model finds that it was also released at 1.3
    readings = [(1.2, [note(1.0, 1.2, PEDAL, hasOffset=False)]), (2.1, [note(1.0, 1.8, PEDAL)]),
                (2.2, [note(1.0, 1.3, PEDAL), note(1.35, 1.8, PEDAL)])]
    assert follow(readings) == [("pedalOn", 1.0, PEDAL, 1.2), ("pedalOff", 1.8, PEDAL, 2.1)]


def test_new_note_never_starts_before_the_end_that_has_been_sent():
    readings = [(1.6, [note(1.0, 1.31)]), (1.7, [note(1.0, 1.28), note(1.29, 1.7, hasOffset=False)])]
    assert follow(readings) == [("noteOn", 1.0, 60, 1.6), ("noteOff", 1.31, 60, 1.6), ("noteOn", 1.31, 60, 1.7)]


@pytest.mark.parametrize("nReading", [1, 2, 5, 40, 400])
def test_events_are_consistent_with_random_readings(nReading):
    generator = torch.Generator().manual_seed(nReading)
    rand = lambda: torch.rand(1, generator=generator).item()
    tracker = EventTracker()
    held, released = {}, {}
    events = []
    for i in range(nReading):
        now = 1+i*0.2
        notes = []
        for pitch in (PEDAL, 60, 61):
            t = max(0, now-2*rand())
            while t < now and rand() < 0.8:
                end = min(now, t+0.5*rand())
                sure = [None if rand() < 0.2 else 8*rand() for _ in range(2)]
                notes.append(note(t, end, pitch, rand() < 0.8, end < now, 70, *sure))
                t = end+0.1*rand()
        events += tracker.update(notes, now)
    events += tracker.close()

    for e in events:
        if e.type.endswith("On"):
            assert e.pitch not in held
            assert e.time >= released.get(e.pitch, 0)
            held[e.pitch] = e.time
        else:
            assert e.time > held.pop(e.pitch)
            released[e.pitch] = e.time
    assert not held


def scriptedModel(played, segmentSize=16):
    """ a perfect model for the notes given, that finds them in the part of the music that it receives """
    model = SimpleNamespace(fs=FS, hopSize=1024, windowSize=4096, segmentSizeInSecond=segmentSize, windows=[],
                            getDevice=lambda: torch.device("cpu"))

    def transcribeFrames(frames, lastFrameIdx):
        # each sample holds its own time, see samples(): the last ones tell where the window ends
        end = frames.max().item()
        begin = end-segmentSize
        model.windows.append((frames.shape, lastFrameIdx))
        notes = []
        for start, stop, pitch in played:
            if start < end and stop > begin:
                notes.append(note(max(start, begin)-begin, min(stop, end)-begin, pitch, start >= begin, stop < end))
        return [notes], []

    model.transcribeFrames = transcribeFrames
    return model


def samples(begin, end):
    return (torch.arange(round(begin*FS), round(end*FS))+1)/FS


def playScripted(played, times, stereo=False, **options):
    live = LiveTranscriber(scriptedModel(played), incremental=False, **options)
    events = []
    for begin, end in zip([0]+times, times):
        x = samples(begin, end)
        events += live.feed(x.unsqueeze(-1).repeat(1, 2) if stereo else x)
    events += live.stop()
    return [(e.type, round(e.time, 2), e.pitch) for e in events], live


PLAYED = [(0.5, 1.0, 60), (0.9, 18.5, 40), (1.0, 1.4, 60), (17.0, 17.2, 72), (18.9, 19.5, 72)]
EXPECTED = sorted([("noteOn", a, p) for a, _, p in PLAYED] + [("noteOff", min(b, 19.0), p) for _, b, p in PLAYED],
                  key=lambda e: (e[1], e[2], e[0]))


@pytest.mark.parametrize("step", [0.1, 0.25, 3.0, 19.0])
@pytest.mark.parametrize("stereo", [False, True])
def test_music_is_followed_with_any_block_size(step, stereo):
    times = [min((i+1)*step, 19.0) for i in range(math.ceil(19/step))]
    events, _ = playScripted(PLAYED, times, stereo)
    assert sorted(events, key=lambda e: (e[1], e[2], e[0])) == EXPECTED


def test_model_always_gets_a_whole_window():
    _, live = playScripted(PLAYED, [0.5, 1.0, 9.0])
    nFrame = 691
    assert {shape for shape, _ in live.reader.model.windows} == {torch.Size([1, 1, nFrame, 4096])}
    # the same as in TransKun.transcribe()
    assert {last for _, last in live.reader.model.windows} == {689}


def test_small_blocks_are_grouped():
    times = [0.01*(i+1) for i in range(100)]
    _, live = playScripted([], times, updateInterval=0.1)
    # one update every 0.1 s, and one for stop()
    assert len(live.reader.model.windows) in (10, 11)


def test_stop_without_sound():
    live = LiveTranscriber(scriptedModel([]), incremental=False)
    assert live.stop() == []


def test_stop_reads_the_last_samples():
    # too little sound for an update, but nothing follows
    events, _ = playScripted([(0.5, 1.03, 60)], [1.0, 1.05], updateInterval=0.1)
    assert events == [("noteOn", 0.5, 60), ("noteOff", 1.03, 60)]
