"""Known-answer tests for error_analysis on invented data."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import error_analysis as ea


def test_jaccard():
    assert ea.jaccard(["a"], ["a"]) == 1
    assert ea.jaccard(["a"], ["b"]) == 0
    assert ea.jaccard(["a", "b"], ["a"]) == 0.5


def test_demo_analysis():
    categories, reference, ai, kw = ea.demo_data()
    report = ea.analyse(reference, ai, kw, categories)
    assert report["totals"]["ai"] == {"false_positives": 1, "false_negatives": 2}
    assert report["totals"]["keyword"] == {"false_positives": 5, "false_negatives": 4}
    assert len(report["comparison"]["ai_better"]) == 4
    assert [e["name"] for e in report["comparison"]["keyword_better"]] == ["skill-3"]
    assert report["confusions"]["keyword"][0] == {"missed": "debugging", "predicted": "testing", "count": 2}


def test_failed_predictions_are_skipped():
    categories, reference, ai, kw = ea.demo_data()
    first = next(iter(ai))
    ai[first] = {"status": "error", "categories": None}
    report = ea.analyse(reference, ai, kw, categories)
    assert report["skipped"]["ai"] == [first]


def test_main_demo_writes_files(tmp_path):
    out = tmp_path / "out"
    assert ea.main(["--demo", "--out", str(out)]) == 0
    assert {p.name for p in out.iterdir()} == {"error_analysis.md", "error_analysis.json", "errors.csv"}
