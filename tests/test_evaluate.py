import pytest

from evaluate import evaluate, metrics, read_annotations, save, write_template


# metrics

def test_perfect_counts():
    m = metrics([(10, 10), (12, 12)])
    assert m == {"clips": 2, "mae": 0, "accuracy": 100, "exact": 100, "within_one": 100}


def test_metrics_with_errors():
    m = metrics([(10, 9), (10, 12), (10, 10), (10, 10)])  # erori 1, 2, 0, 0
    assert m["mae"] == pytest.approx(0.75)
    assert m["accuracy"] == pytest.approx(100 * (1 - 3 / 40))
    assert m["exact"] == pytest.approx(50)
    assert m["within_one"] == pytest.approx(75)


def test_accuracy_never_negative():
    assert metrics([(1, 10)])["accuracy"] == 0


def test_clips_without_reps():
    assert metrics([(0, 0)])["accuracy"] == 100
    assert metrics([(0, 1)])["accuracy"] == 0


def test_metrics_need_clips():
    with pytest.raises(ValueError):
        metrics([])


# read_annotations

def test_reads_comma_and_semicolon_files(tmp_path):
    comma = tmp_path / "a.csv"
    comma.write_text("clip,repetari,persoana\nx.mp4,10,A\n", encoding="utf-8")
    semicolon = tmp_path / "b.csv"
    semicolon.write_text("﻿Clip;Repetari\ny.mp4;12\n", encoding="utf-8")  # Excel: BOM si ';'
    assert read_annotations(comma) == [{"clip": "x.mp4", "exercitiu": "genuflexiuni", "repetari": 10, "persoana": "A"}]
    assert read_annotations(semicolon) == [{"clip": "y.mp4", "exercitiu": "genuflexiuni", "repetari": 12, "persoana": ""}]


def test_reads_the_exercise_column(tmp_path):
    path = tmp_path / "a.csv"
    path.write_text("clip,exercitiu,repetari\nx.mp4,Flotari,8\ny.mp4,,5\n", encoding="utf-8")
    assert [r["exercitiu"] for r in read_annotations(path)] == ["flotari", "genuflexiuni"]


def test_unknown_exercise_is_reported(tmp_path):
    path = tmp_path / "a.csv"
    path.write_text("clip,exercitiu,repetari\nx.mp4,abdomene,8\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="abdomene"):
        read_annotations(path)


def test_rows_without_reps_are_skipped(tmp_path):
    path = tmp_path / "a.csv"
    path.write_text("clip,repetari\nx.mp4,\ny.mp4,3\n", encoding="utf-8")
    assert [r["clip"] for r in read_annotations(path)] == ["y.mp4"]


def test_invalid_reps_are_reported(tmp_path):
    path = tmp_path / "a.csv"
    path.write_text("clip,repetari\nx.mp4,zece\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="randul 2"):
        read_annotations(path)


# write_template

def test_template_adds_only_new_videos(tmp_path):
    for name in ("b.mp4", "a.MOV", "notes.txt"):
        (tmp_path / name).write_bytes(b"")
    path = tmp_path / "adnotari.csv"
    assert write_template(path, tmp_path) == ["a.MOV", "b.mp4"]
    (tmp_path / "c.mp4").write_bytes(b"")
    assert write_template(path, tmp_path) == ["c.mp4"]
    lines = path.read_text(encoding="utf-8").splitlines()
    assert lines == ["clip,exercitiu,repetari,persoana", "a.MOV,,,", "b.mp4,,,", "c.mp4,,,"]


def test_template_keeps_excel_separator(tmp_path):
    path = tmp_path / "adnotari.csv"
    path.write_bytes(b"clip;repetari;persoana\r\nold.mp4;5;A")  # fara rand nou la final
    (tmp_path / "new.mp4").write_bytes(b"")
    write_template(path, tmp_path)
    assert path.read_text(encoding="utf-8").splitlines() == ["clip;repetari;persoana", "old.mp4;5;A", "new.mp4;;"]


# evaluate + save

def test_missing_clip_is_reported_not_fatal(tmp_path, capsys):
    rows = [{"clip": "lipsa.mp4", "repetari": 3, "persoana": ""}]
    results = evaluate(rows, tmp_path, 90, 160, 5)
    assert results[0]["numarat"] is None
    assert "Clipul nu exista" in results[0]["problema"]
    out = tmp_path / "evaluare.csv"
    save(results, out)
    assert out.read_text(encoding="utf-8").splitlines()[1].startswith("lipsa.mp4,genuflexiuni,,3,,,")


def test_evaluate_uses_the_counter_of_each_exercise(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr("evaluate.run", lambda path, exercise, **kwargs: calls.append(exercise) or 9)
    rows = [{"clip": "x.mp4", "exercitiu": "flexii", "repetari": 10, "persoana": "A"},
            {"clip": "y.mp4", "repetari": 9, "persoana": ""}]  # fara exercitiu -> genuflexiuni
    results = evaluate(rows, tmp_path)
    assert calls == ["flexii", "genuflexiuni"]
    assert [(r["numarat"], r["eroare"]) for r in results] == [(9, -1), (9, 0)]
