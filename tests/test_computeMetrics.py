"""
The command transkunEval.
"""
import json
import sys

import pytest

from transkun import computeMetrics
from transkun.Data import Note, writeMidi


def melody(shift=0.0, transpose=0):
    return [Note(0.5*i+shift, 0.5*i+0.4+shift, 60+transpose+i%12, 60+i) for i in range(1, 31)]


@pytest.fixture
def folders(tmp_path):
    for name in ("est", "truth"):
        (tmp_path/name/"sub").mkdir(parents=True)

    def write(name, notes, folder):
        writeMidi(notes).write(str(tmp_path/folder/name))

    def run(monkeypatch, *options):
        output = tmp_path/"result.json"
        monkeypatch.setattr(sys, "argv", ["transkunEval", str(tmp_path/"est"), str(tmp_path/"truth"),
                                          "--outputJSON", str(output), *options])
        computeMetrics.main()
        return json.loads(output.read_text())

    return write, run


# index of the F1 in [precision, recall, F1, overlap]
F1 = 2


def test_default_options(folders, monkeypatch, capsys):
    write, run = folders
    write("a.mid", melody(), "est")
    write("a.mid", melody(), "truth")
    write("sub/b.mid", melody()[:15], "est")
    write("sub/b.mid", melody(), "truth")

    result = run(monkeypatch)
    f1 = {e["name"].replace("\\", "/"): e["metrics"]["note"][F1] for e in result["detailed"]}
    assert f1 == {"a.mid": pytest.approx(1), "sub/b.mid": pytest.approx(2/3)}
    assert result["aggregated"]["note"][F1] == pytest.approx((1+2/3)/2)
    assert "note+velocity+offset" in capsys.readouterr().out


def test_onset_tolerance_is_applied(folders, monkeypatch):
    write, run = folders
    write("a.mid", melody(shift=0.03), "est")
    write("a.mid", melody(), "truth")

    assert run(monkeypatch)["aggregated"]["note"][F1] == pytest.approx(1)
    assert run(monkeypatch, "--onsetTolerance", "0.01")["aggregated"]["note"][F1] == 0
    # the shift is removed first
    aligned = run(monkeypatch, "--onsetTolerance", "0.01", "--alignOnset")
    assert aligned["aggregated"]["note"][F1] == pytest.approx(1)


@pytest.mark.parametrize("options", [[], ["--alignOnset"]])
def test_file_without_any_correct_note(folders, monkeypatch, options):
    write, run = folders
    write("a.mid", melody(), "est")
    write("a.mid", melody(), "truth")
    write("wrong.mid", melody(transpose=30), "est")
    write("wrong.mid", melody(), "truth")
    assert run(monkeypatch, *options)["aggregated"]["note"][F1] == pytest.approx(0.5)


def test_nothing_to_compare(folders, monkeypatch):
    write, run = folders
    write("a.mid", melody(), "est")
    with pytest.raises(SystemExit, match="no MIDI file"):
        run(monkeypatch)
