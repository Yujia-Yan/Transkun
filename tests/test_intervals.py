"""
Conversion between notes and frame intervals, and clean-up of overlapping notes.
"""
import pytest

from transkun.Data import Note, prepareIntervals, resolveOverlapping, validateNotes

HOP = 1024/44100
PITCHES = [-64, 60, 61]


def test_intervals_keep_the_exact_time():
    notes = [Note(0.5, 1.0, 60, 80), Note(1.2, 1.5, 60, 90), Note(0.1, 2.0, -64, 127)]
    data = prepareIntervals(notes, HOP, PITCHES)

    assert [len(track) for track in data["intervals"]] == [1, 2, 0]
    assert data["velocity"] == [[127], [80, 90], []]

    for (begin, end), (refineBegin, refineEnd), note in zip(
            data["intervals"][1], data["endPointRefine"][1], notes[:2]):
        assert (begin+refineBegin)*HOP == pytest.approx(note.start)
        assert (end+refineEnd)*HOP == pytest.approx(note.end)
        assert abs(refineBegin) <= 0.5 and abs(refineEnd) <= 0.5


def test_intervals_keep_the_boundary_flags():
    notes = [Note(0.0, 1.0, 60, 80, hasOnset=False, hasOffset=True),
             Note(1.5, 2.0, 60, 80, hasOnset=True, hasOffset=False)]
    data = prepareIntervals(notes, HOP, PITCHES)
    assert data["endPointPresence"][1] == [(False, True), (True, False)]


def test_notes_too_close_to_separate_are_merged():
    # both notes fall on the same frames
    notes = [Note(1.0, 1.001, 60, 80), Note(1.002, 1.003, 60, 90)]
    data = prepareIntervals(notes, HOP, PITCHES)
    assert len(data["intervals"][1]) == 1
    assert data["velocity"][1] == [80]


def test_overlapping_notes_of_a_pitch_are_cut():
    notes = resolveOverlapping([Note(0.0, 2.0, 60, 80), Note(1.0, 3.0, 60, 90), Note(0.5, 2.5, 61, 70)])
    validateNotes(notes)
    assert [(n.start, n.end, n.pitch) for n in notes] == [(0.0, 1.0, 60), (0.5, 2.5, 61), (1.0, 3.0, 60)]


def test_notes_without_duration_are_removed_silently(capsys):
    notes = resolveOverlapping([Note(1.0, 2.0, 60, 80), Note(1.0, 1.5, 60, 90), Note(3.0, 3.0, 61, 70)])
    assert [(n.start, n.end, n.pitch) for n in notes] == [(1.0, 2.0, 60)]
    assert capsys.readouterr().out == ""
