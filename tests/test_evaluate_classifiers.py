"""Known-answer and file-contract tests; no real reference labels or model calls."""

import csv
import json
import sys
from pathlib import Path

import pytest
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import evaluate_classifiers as evaluation


def write_jsonl(path, records):
    path.write_text("".join(json.dumps(row) + "\n" for row in records), encoding="utf-8")
    return path


@pytest.fixture
def files(tmp_path):
    categories, reference, predictions = evaluation.demo_data()
    labels = [{"content_hash": key, "categories": value["categories"], "split": "evaluation",
               "name": f"invented-{index}", "annotator": "Example", "notes": ""}
              for index, (key, value) in enumerate(reference.items())]
    baseline = [{"content_hash": key, **value} for key, value in predictions["example_a"].items()]
    ai = [{"content_hash": key, "categories": value["categories"], "status": "ok",
           "model": "invented-test-model", "run_id": "test-run"} for key, value in reference.items()]
    taxonomy = tmp_path / "categories.yaml"
    taxonomy.write_text(yaml.safe_dump({"categories": [{"id": cat} for cat in categories]}), encoding="utf-8")
    selection = tmp_path / "selection.json"
    selection.write_text(json.dumps({"evaluation_count": 4, "selection": [
        {"content_hash": row["content_hash"], "split": "evaluation"} for row in labels
    ]}), encoding="utf-8")
    return {"categories": categories, "reference": reference, "predictions": predictions,
            "labels": write_jsonl(tmp_path / "labels.jsonl", labels), "label_rows": labels,
            "baseline": write_jsonl(tmp_path / "baseline.jsonl", baseline), "baseline_rows": baseline,
            "ai": write_jsonl(tmp_path / "ai.jsonl", ai), "ai_rows": ai,
            "taxonomy": taxonomy, "selection": selection, "out": tmp_path / "report"}


def arguments(files):
    return ["--labels", str(files["labels"]), "--selection", str(files["selection"]),
            "--categories", str(files["taxonomy"]), "--predictions", f"keyword={files['baseline']}",
            "--predictions", f"ai={files['ai']}", "--out", str(files["out"])]


def test_known_multilabel_answers(files):
    result = evaluation.evaluate(files["reference"], files["predictions"]["example_a"], files["categories"])
    assert result["metrics"]["micro_precision"] == pytest.approx(3 / 4)
    assert result["metrics"]["micro_recall"] == pytest.approx(3 / 5)
    assert result["metrics"]["micro_f1"] == pytest.approx(2 / 3)
    assert result["metrics"]["macro_f1"] == pytest.approx(0.45)
    assert result["metrics"]["exact_match_accuracy"] == pytest.approx(0.5)
    assert result["metrics"]["hamming_loss"] == pytest.approx(3 / 16)
    testing = result["per_category"][0]
    assert testing["precision"] == pytest.approx(2 / 3)
    assert testing["recall"] == 1
    assert testing["f1"] == pytest.approx(0.8)
    assert [testing[field] for field in ("support", "tp", "fp", "fn", "tn")] == [2, 2, 1, 0, 1]


def test_perfect_predictions_and_absent_categories(files):
    result = evaluation.evaluate(files["reference"], files["reference"], files["categories"])
    assert result["metrics"]["micro_f1"] == result["metrics"]["macro_f1"] == 1
    assert result["metrics"]["hamming_loss"] == 0
    extended = evaluation.evaluate(files["reference"], files["reference"], files["categories"] + ["security"])
    assert extended["metrics"]["macro_f1"] == pytest.approx(4 / 5)
    assert extended["per_category"][-1]["support"] == extended["per_category"][-1]["f1"] == 0


def test_matching_uses_hash_not_order_or_name(files):
    write_jsonl(files["ai"], [{**row, "name": "same-name"} for row in reversed(files["ai_rows"])])

    assert evaluation.main(arguments(files)) == 0
    report = json.loads((files["out"] / "report.json").read_text(encoding="utf-8"))
    assert report["classifiers"]["ai"]["metrics"]["micro_f1"] == 1


@pytest.mark.parametrize("missing", [True, False])
def test_missing_and_failed_are_rejected_then_penalized(files, missing):
    predictions = dict(files["predictions"]["example_a"])
    skill_id = list(predictions)[-1]
    if missing:
        del predictions[skill_id]
    else:
        predictions[skill_id] = {"status": "error", "categories": None, "error": "timeout"}
    with pytest.raises(ValueError, match="Incomplete predictions"):
        evaluation.evaluate(files["reference"], predictions, files["categories"])
    result = evaluation.evaluate(files["reference"], predictions, files["categories"], allow_incomplete=True)
    assert result["complete"] is False
    assert result["coverage"]["successful_count"] == 3
    assert result["coverage"]["reference_count"] == 4
    assert result["metrics"]["micro_f1"] == pytest.approx(0.5)
    assert result["per_category"][-1]["fn"] == 1
    assert result["per_category"][-1]["tp"] == 0


@pytest.mark.parametrize("patch,match", [
    ({"categories": []}, "nonempty list"),
    ({"categories": None}, "nonempty list"),
    ({"categories": "testing"}, "nonempty list"),
    ({"categories": [1]}, "must be strings"),
    ({"categories": ["non-software"]}, "unknown categories"),
    ({"categories": ["testing", "testing"]}, "duplicate category"),
    ({"categories": ["other", "testing"]}, "cannot be combined"),
    ({"status": "pending"}, "status must"),
    ({"status": "error", "categories": ["testing"]}, "error row cannot"),
    ({"content_hash": "invalid"}, "SHA-256"),
])
def test_invalid_prediction_rows_fail(files, patch, match):
    write_jsonl(files["baseline"], [{**files["baseline_rows"][0], **patch}])
    with pytest.raises(ValueError, match=match):
        evaluation.load_records(files["baseline"], files["categories"])


@pytest.mark.parametrize("content,match", [("", "no records"), ("{bad}\n", "invalid JSON"), ("[]\n", "JSON object")])
def test_invalid_jsonl_fails(files, content, match):
    files["baseline"].write_text(content, encoding="utf-8")
    with pytest.raises(ValueError, match=match):
        evaluation.load_records(files["baseline"], files["categories"])


def test_duplicate_hashes_rejected(files):
    write_jsonl(files["baseline"], files["baseline_rows"] * 2)
    with pytest.raises(ValueError, match="duplicate content_hash"):
        evaluation.load_records(files["baseline"], files["categories"])


@pytest.mark.parametrize("field", ["run_id", "model"])
def test_mixed_runs_or_models_rejected(files, field):
    files["ai_rows"][0][field] = "different"
    write_jsonl(files["ai"], files["ai_rows"])
    with pytest.raises(ValueError, match=f"mixed {field}"):
        evaluation.load_records(files["ai"], files["categories"])


def test_error_record_is_accepted_as_failure(files):
    write_jsonl(files["baseline"], [{**files["baseline_rows"][0], "status": "error", "categories": None}])
    result = evaluation.load_records(files["baseline"], files["categories"])
    assert next(iter(result.values()))["status"] == "error"


@pytest.mark.parametrize("patch,match", [({"split": "pilot"}, "exclude practice"), ({"status": "pending"}, "not done")])
def test_practice_or_pending_reference_rejected(files, patch, match):
    write_jsonl(files["labels"], [{**files["label_rows"][0], **patch}])
    with pytest.raises(ValueError, match=match):
        evaluation.load_records(files["labels"], files["categories"], reference=True)


def test_reference_must_cover_entire_selection(files):
    reference = dict(files["reference"])
    reference.pop(next(iter(reference)))
    with pytest.raises(ValueError, match="complete evaluation selection"):
        evaluation.verify_selection(reference, files["selection"])


@pytest.mark.parametrize("field", ["excluded_taxonomy_review", "excluded_prior_run"])
def test_development_example_leak_rejected(files, field):
    manifest = json.loads(files["selection"].read_text(encoding="utf-8"))
    manifest[field] = [next(iter(files["reference"]))]
    files["selection"].write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="overlaps"):
        evaluation.verify_selection(files["reference"], files["selection"])


def test_extra_predictions_are_not_scored(files):
    predictions = {**files["reference"], "f" * 64: {"categories": ["other"]}}
    result = evaluation.evaluate(files["reference"], predictions, files["categories"])
    assert result["metrics"]["micro_f1"] == 1
    assert result["coverage"]["ignored_extra_count"] == 1


def test_cli_exports_csv_and_provenance_without_overwriting(files):
    assert evaluation.main(arguments(files)) == 0
    report_path = files["out"] / "report.json"
    before = report_path.read_bytes()
    report = json.loads(before)
    assert report["synthetic_demo"] is False
    assert report["reference_count"] == 4
    assert set(report["classifiers"]) == {"keyword", "ai"}
    assert report["provenance"]["labels"]["sha256"] == evaluation.file_info(files["labels"])["sha256"]
    with (files["out"] / "summary.csv").open(encoding="utf-8", newline="") as source:
        summary = list(csv.DictReader(source))
    assert len(summary) == 2
    assert float(summary[0]["micro_f1"]) == pytest.approx(2 / 3)
    with (files["out"] / "per_category.csv").open(encoding="utf-8", newline="") as source:
        assert len(list(csv.DictReader(source))) == 8
    assert b"\r\r\n" not in (files["out"] / "summary.csv").read_bytes()
    with pytest.raises(SystemExit) as error:
        evaluation.main(arguments(files))
    assert error.value.code == 2
    assert report_path.read_bytes() == before


def test_cli_failure_does_not_create_report(files):
    write_jsonl(files["ai"], files["ai_rows"][:1])
    with pytest.raises(SystemExit) as error:
        evaluation.main(arguments(files))
    assert error.value.code == 2
    assert not files["out"].exists()
    assert evaluation.main(arguments(files) + ["--allow-incomplete"]) == 0
    report = json.loads((files["out"] / "report.json").read_text(encoding="utf-8"))
    assert report["classifiers"]["ai"]["coverage"]["successful_count"] == 1


def test_demo_is_explicitly_synthetic_and_requires_no_inputs(tmp_path):
    output = tmp_path / "demo"
    assert evaluation.main(["--demo", "--out", str(output)]) == 0
    report = json.loads((output / "report.json").read_text(encoding="utf-8"))
    assert report["synthetic_demo"] is True
    assert report["provenance"] == {}
    assert report["classifiers"]["example_a"]["metrics"]["micro_f1"] == pytest.approx(2 / 3)
