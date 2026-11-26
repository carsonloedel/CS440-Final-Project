"""Known-answer tests for issue #9 using invented skills and predictions."""

import csv
import hashlib
import json
import sys
from pathlib import Path

import pytest
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import category_distribution as distribution


def write_jsonl(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


@pytest.fixture
def files(tmp_path):
    categories, _, predictions = distribution.demo_data()
    source_rows, prediction_rows = [], []
    for index, row in enumerate(predictions.values(), 1):
        content = f"# Invented example {index}\n\nMade-up test content."
        skill_id = hashlib.sha256(content.encode("utf-8")).hexdigest()
        source_rows.append({"name": f"invented-{index}", "description": "Test fixture",
                            "content": content, "content_hash": skill_id})
        prediction_rows.append({"content_hash": skill_id, **row})
    source = tmp_path / "source.csv"
    with source.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(source_rows[0]))
        writer.writeheader()
        writer.writerows(source_rows)
    prediction_path = tmp_path / "predictions.jsonl"
    write_jsonl(prediction_path, prediction_rows)
    taxonomy = tmp_path / "categories.yaml"
    taxonomy.write_text(yaml.safe_dump({"categories": [{"id": category} for category in categories]}), encoding="utf-8")
    return {"source": source, "predictions": prediction_path, "categories": taxonomy,
            "rows": prediction_rows, "out": tmp_path / "output"}


def arguments(files):
    return ["--source", str(files["source"]), "--predictions", str(files["predictions"]),
            "--categories", str(files["categories"]), "--name", "Invented test predictions", "--out", str(files["out"])]


def test_known_counts_percentages_and_multilabel_summary():
    categories, source_ids, predictions = distribution.demo_data()
    report = distribution.analyse(source_ids, predictions, categories)
    counts = {row["category"]: row["skill_count"] for row in report["category_frequencies"]}
    assert counts == {"testing": 3, "documentation": 3, "development": 2, "other": 1, "security": 0}
    percentages = {row["category"]: row["percentage"] for row in report["category_frequencies"]}
    assert percentages["testing"] == percentages["documentation"] == 50
    assert percentages["development"] == pytest.approx(100 / 3)
    assert sum(percentages.values()) == pytest.approx(150)
    assert report["summary"]["total_label_assignments"] == 9
    assert report["summary"]["mean_labels_per_skill"] == 1.5
    assert report["summary"]["multi_label_skill_count"] == 3
    assert report["summary"]["multi_label_percentage"] == 50
    assert report["summary"]["unrepresented_categories"] == ["security"]


def test_pairs_are_unordered_counted_once_and_include_zeros():
    categories, source_ids, predictions = distribution.demo_data()
    for row in predictions.values():
        row["categories"].reverse()
    report = distribution.analyse(source_ids, predictions, categories)
    assert len(report["cooccurrence"]) == 10
    pairs = {frozenset((row["category_a"], row["category_b"])): row for row in report["cooccurrence"]}
    assert pairs[frozenset(("testing", "documentation"))]["skill_count"] == 2
    assert pairs[frozenset(("testing", "documentation"))]["percentage"] == pytest.approx(100 / 3)
    assert pairs[frozenset(("development", "documentation"))]["skill_count"] == 1
    assert all(row["skill_count"] == 0 for pair, row in pairs.items() if "other" in pair)
    assert sum(row["skill_count"] for row in report["cooccurrence"]) == 3


@pytest.mark.parametrize("failure", [False, True])
def test_incomplete_coverage_requires_opt_in_and_uses_success_denominator(failure):
    categories, source_ids, predictions = distribution.demo_data()
    skill_id = next(iter(predictions))
    if failure:
        predictions[skill_id] = {"status": "error", "categories": None}
    else:
        del predictions[skill_id]
    with pytest.raises(ValueError, match="Incomplete predictions"):
        distribution.analyse(source_ids, predictions, categories)
    report = distribution.analyse(source_ids, predictions, categories, allow_incomplete=True)
    assert report["complete"] is False
    assert report["denominator"]["skill_count"] == 5
    assert report["coverage"]["source_count"] == 6
    assert report["coverage"]["successful_percentage"] == pytest.approx(500 / 6)
    assert report["category_frequencies"][0]["percentage"] == 40
    assert report["category_frequencies"][1]["percentage"] == 60
    assert report["category_frequencies"][3]["skill_count"] == 1  # Failure was not relabelled as other.
    assert len(report["coverage"]["failed_ids" if failure else "missing_ids"]) == 1


def test_zero_success_and_empty_source_rejected():
    categories, source_ids, _ = distribution.demo_data()
    with pytest.raises(ValueError, match="No successful predictions"):
        distribution.analyse(source_ids, {}, categories, allow_incomplete=True)
    with pytest.raises(ValueError, match="Source cohort is empty"):
        distribution.analyse(set(), {}, categories)


def test_extra_predictions_ignored_and_order_does_not_matter():
    categories, source_ids, predictions = distribution.demo_data()
    original = distribution.analyse(source_ids, predictions, categories)
    predictions = dict(reversed(list(predictions.items())))
    predictions["f" * 64] = {"categories": ["security"]}
    report = distribution.analyse(source_ids, predictions, categories)
    assert report["coverage"]["ignored_extra_count"] == 1
    assert report["category_frequencies"] == original["category_frequencies"]
    assert report["coverage"]["successful_ids_sha256"] == original["coverage"]["successful_ids_sha256"]


def test_single_label_only_has_no_pairs():
    categories, source_ids, predictions = distribution.demo_data()
    predictions = {skill_id: {"categories": ["testing"]} for skill_id in source_ids}
    report = distribution.analyse(source_ids, predictions, categories)
    assert all(row["skill_count"] == 0 for row in report["cooccurrence"])
    assert report["summary"]["mean_labels_per_skill"] == 1
    assert report["summary"]["multi_label_percentage"] == 0


def test_summary_describes_predictions_ties_and_recurring_pairs():
    categories, source_ids, predictions = distribution.demo_data()
    report = distribution.analyse(source_ids, predictions, categories)
    report.update(name="Invented", synthetic_demo=True)
    text = distribution.render_summary(report)
    assert "SYNTHETIC DEMO" in text
    assert "documentation, testing (3 skills each, 50.0%)" in text
    assert "testing + documentation: 2 skills" in text
    assert "sum to more than 100%" in text
    assert "not verified human labels or accuracy measurements" in text


def test_cli_exports_counts_csvs_images_and_provenance(files):
    assert distribution.main(arguments(files)) == 0
    assert {path.name for path in files["out"].iterdir()} == {
        "category_frequencies.csv", "cooccurrence.csv", "labels_per_skill.csv",
        "category_frequencies.png", "cooccurrence.png", "summary.md", "report.json",
    }
    report = json.loads((files["out"] / "report.json").read_text(encoding="utf-8"))
    assert report["synthetic_demo"] is False
    assert report["complete"] is True
    assert report["provenance"]["source"]["sha256"] == hashlib.sha256(files["source"].read_bytes()).hexdigest()
    assert report["coverage"]["source_count"] == 6
    with (files["out"] / "category_frequencies.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 5
    assert rows[0]["skill_count"] == "3"
    assert float(rows[0]["percentage"]) == 50
    for filename in ("category_frequencies.png", "cooccurrence.png"):
        assert (files["out"] / filename).read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    for filename in ("category_frequencies.csv", "cooccurrence.csv", "labels_per_skill.csv"):
        assert b"\r\r\n" not in (files["out"] / filename).read_bytes()


def test_existing_output_is_preserved(files):
    files["out"].mkdir()
    marker = files["out"] / "keep.txt"
    marker.write_text("Keep this", encoding="utf-8")
    with pytest.raises(SystemExit) as error:
        distribution.main(arguments(files))
    assert error.value.code == 2
    assert marker.read_text(encoding="utf-8") == "Keep this"
    assert len(list(files["out"].iterdir())) == 1


@pytest.mark.parametrize("labels", [["unknown"], ["testing", "testing"], ["other", "testing"], []])
def test_invalid_labels_rejected_before_outputs_are_created(files, labels):
    files["rows"][0]["categories"] = labels
    write_jsonl(files["predictions"], files["rows"])
    with pytest.raises(SystemExit) as error:
        distribution.main(arguments(files))
    assert error.value.code == 2
    assert not files["out"].exists()


def test_duplicate_prediction_id_rejected(files):
    write_jsonl(files["predictions"], files["rows"] + [files["rows"][0]])
    with pytest.raises(SystemExit) as error:
        distribution.main(arguments(files))
    assert error.value.code == 2
    assert not files["out"].exists()


def test_incomplete_cli_marks_report_partial(files):
    write_jsonl(files["predictions"], files["rows"][1:])
    with pytest.raises(SystemExit):
        distribution.main(arguments(files))
    assert not files["out"].exists()
    assert distribution.main(arguments(files) + ["--allow-incomplete"]) == 0
    report = json.loads((files["out"] / "report.json").read_text(encoding="utf-8"))
    assert report["complete"] is False
    assert report["denominator"]["skill_count"] == 5
    assert "PARTIAL REPORT" in (files["out"] / "summary.md").read_text(encoding="utf-8")


def test_demo_reads_no_project_data(tmp_path):
    output = tmp_path / "demo"
    assert distribution.main(["--demo", "--out", str(output)]) == 0
    report = json.loads((output / "report.json").read_text(encoding="utf-8"))
    assert report["synthetic_demo"] is True
    assert report["provenance"] == {}
    assert report["coverage"]["source_count"] == 6


def test_demo_rejects_real_input_overrides(files):
    with pytest.raises(SystemExit) as error:
        distribution.main(arguments(files) + ["--demo"])
    assert error.value.code == 2
    assert not files["out"].exists()
