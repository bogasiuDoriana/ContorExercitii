import pytest

from evaluate import evaluate, metrics, read_annotations, report

def test_metrics():
    mae, accuracy, within_one = metrics([(10, 10), (10, 12), (10, 9)])
    assert mae == pytest.approx(1)
    assert accuracy == pytest.approx(90)
    assert within_one == pytest.approx(100 * 2 / 3)


def test_evaluate_with_annotations(tmp_path):
    path = tmp_path / "adnotari.csv"
    path.write_text("clip,exercitiu,repetari,persoana\na.mp4,squat,10,Ana\nb.mp4,curl,12,Ioana\n", encoding="utf-8")
    annotations = read_annotations(path)
    assert annotations[0]["clip"] == str(tmp_path / "a.mp4")
    results = evaluate(annotations, count=lambda clip, exercise: 11 if exercise == "squat" else 12)
    assert [r["eroare"] for r in results] == [1, 0]
    lines = report(results)
    assert lines[0].startswith("TOTAL")
    assert any("persoana = Ana" in line for line in lines)
    assert any("exercitiu = curl" in line for line in lines)
