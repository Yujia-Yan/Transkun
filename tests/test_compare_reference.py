"""
The comparison tool must notice every kind of difference.
"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent/"tools"))

from compare_reference import compareEvents, compareResults

TOLERANCE = 0.0005
EVENTS = [[1.0, 2.0, 60, 80, True, True],
          [1.0, 3.0, 64, 70, True, True],
          [2.5, 4.0, 60, 90, True, True],
          [0.5, 9.0, -64, 127, True, True]]


def changed(idx, position, value):
    events = [list(e) for e in EVENTS]
    events[idx][position] = value
    return events


def kinds(new):
    return [d[0] for d in compareEvents(EVENTS, new, TOLERANCE)[0]]


def test_identical_events():
    assert compareEvents(EVENTS, EVENTS[::-1], TOLERANCE) == ([], 0.0)


def test_rounding_is_accepted_and_reported():
    differences, deviation = compareEvents(EVENTS, changed(0, 1, 2.0001), TOLERANCE)
    assert differences == []
    assert deviation == pytest.approx(0.0001)


@pytest.mark.parametrize("position, value", [(1, 2.001), (3, 81), (4, False), (5, False)])
def test_changed_event(position, value):
    assert kinds(changed(0, position, value)) == ["changed"]


def test_missing_and_added_events():
    assert kinds(EVENTS[1:]) == ["missing"]
    assert kinds(EVENTS[:-1]) == ["missing"]
    assert kinds(EVENTS+[[5.0, 6.0, 60, 80, True, True]]) == ["added"]
    assert sorted(kinds(changed(0, 2, 61))) == ["added", "missing"]
    assert sorted(kinds(changed(0, 0, 1.01))) == ["added", "missing"]


def test_both_levels_are_compared():
    old = {"segments": [EVENTS, EVENTS, []], "events": EVENTS}
    # an empty last segment may be skipped
    assert compareResults(old, {"segments": [EVENTS, EVENTS], "events": EVENTS}, TOLERANCE) == ([], [], 0.0)

    raw, final, _ = compareResults(old, {"segments": [EVENTS, EVENTS[1:]], "events": EVENTS}, TOLERANCE)
    assert [d[:2] for d in raw] == [(1, "missing")] and final == []

    raw, final, _ = compareResults(old, {"segments": [EVENTS, EVENTS], "events": EVENTS[1:]}, TOLERANCE)
    assert raw == [] and len(final) == 1
