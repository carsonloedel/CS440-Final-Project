import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
import manual_labeling as ml


@pytest.fixture
def study(tmp_path):
    source = []
    for index in range(20):
        content = f"Skill {index}: a distinct synthetic document for software testing."
        source.append({"name": f"skill-{index}", "description": "Synthetic fixture",
                       "content": content, "content_hash": hashlib.sha256(content.encode()).hexdigest()})
    input_path = tmp_path / "source.csv"
    with input_path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(source[0]))
        writer.writeheader()
        writer.writerows(source)
    exclusions = tmp_path / "prior_run.jsonl"
    exclusions.write_text("\n".join(json.dumps({"content_hash": row["content_hash"]}) for row in source[:2]), encoding="utf-8")
    categories = tmp_path / "categories.yaml"
    guidelines = tmp_path / "guidelines.md"
    categories.write_text(json.dumps({"categories": [
        {"id": "testing", "name": "Testing", "description": "Automated software tests"},
        {"id": "other", "name": "Other", "description": "Unclear purpose"},
    ]}), encoding="utf-8")
    guidelines.write_text("Fixture guidelines", encoding="utf-8")
    args = argparse.Namespace(input=input_path, out=tmp_path / "labels", categories=categories,
                              guidelines=guidelines, annotator="Gegee", members=["Gegee", "Aiden", "Carson"], seed=42, total=12, pilot=6,
                              taxonomy_review=2, taxonomy_seed=2026, exclude_results=[exclusions])
    ml.prepare(args, source)
    return args, source


@pytest.mark.parametrize("text", ["", "made_up", "testing;testing", "other;testing", "testing;debugging;documentation"])
def test_invalid_labels_rejected(text):
    with pytest.raises(ValueError):
        ml.parse_labels(text, ["testing", "debugging", "documentation", "other"])


def test_multilabel_and_other_accepted():
    assert ml.parse_labels("debugging;testing", ["testing", "debugging", "other"]) == ["debugging", "testing"]
    assert ml.parse_labels("other", ["other"]) == ["other"]


def test_csv_round_trip_avoids_extra_carriage_returns(study):
    args, source = study
    path = ml.annotation_path(args.out, "Gegee")
    manifest, rows = ml.load_study(args, source, ["testing", "other"], "Gegee")
    rows[0]["notes"] = "First line\nSecond line"
    ml.save_annotations(path, rows)
    assert b"\r\r\n" not in path.read_bytes()
    _, restored = ml.load_study(args, source, ["testing", "other"], "Gegee")
    assert restored == rows


def test_selection_disjoint_and_blank(study):
    args, source = study
    manifest, rows = ml.load_study(args, source, ["testing", "other"])
    selected = {row["content_hash"] for row in rows}
    assert not selected.intersection(manifest["excluded_taxonomy_review"])
    assert not selected.intersection(manifest["excluded_prior_run"])
    assert len(selected) == 12
    assert sum(row["split"] == "pilot" for row in rows) == 6
    assert all(row["status"] == "pending" and row["labels"] == "" for row in rows)
    for member in manifest["annotators"]:
        assigned = [row for row in rows if row["annotator"] == member]
        assert len(assigned) == 4
        assert sum(row["split"] == "pilot" for row in assigned) == 2


def test_reprepare_cannot_overwrite_work(study):
    args, source = study
    with pytest.raises(ValueError, match="already exists"):
        ml.prepare(args, source)


def test_duplicate_annotations_rejected(study):
    args, source = study
    manifest, rows = ml.load_study(args, source, ["testing", "other"], "Gegee")
    rows[1]["content_hash"] = rows[0]["content_hash"]
    ml.save_annotations(ml.annotation_path(args.out, "Gegee"), rows)
    with pytest.raises(ValueError, match="duplicate"):
        ml.load_study(args, source, ["testing", "other"])


def test_resume_skips_saved_and_review_handles_uncertainty(study, monkeypatch):
    args, source = study
    args.action, args.split = "label", "pilot"
    manifest, rows = ml.load_study(args, source, ["testing", "other"], "Gegee")
    aiden_path = ml.annotation_path(args.out, "Aiden")
    aiden_before = aiden_path.read_bytes()
    categories = [{"id": "testing", "description": "Software tests"}, {"id": "other", "description": "Unclear"}]
    answers = iter(["testing", "", "q"])
    monkeypatch.setattr("builtins.input", lambda prompt: next(answers))
    ml.label(args, source, manifest, rows, categories)
    manifest, rows = ml.load_study(args, source, ["testing", "other"], "Gegee")
    assert sum(row["status"] == "done" for row in rows) == 1
    answers = iter(["?", "Need to reconsider purpose"])
    ml.label(args, source, manifest, rows, categories)
    manifest, rows = ml.load_study(args, source, ["testing", "other"], "Gegee")
    assert sum(row["status"] == "uncertain" for row in rows) == 1
    args.action = "review"
    answers = iter(["testing", "Purpose resolved using the taxonomy"])
    ml.label(args, source, manifest, rows, categories)
    assert sum(row["status"] == "done" for row in rows) == 2
    assert aiden_path.read_bytes() == aiden_before


def test_freeze_detects_guideline_changes(study):
    args, source = study
    manifest, rows = ml.load_study(args, source, ["testing", "other"])
    frozen = {"selection_digest": ml.digest(manifest),
              "taxonomy_text": args.categories.read_text(),
              "guidelines_text": args.guidelines.read_text()}
    ml.write_json(args.out / "frozen_guidelines.json", frozen)
    ml.require_frozen(args, manifest)
    args.guidelines.write_text("Changed guidance", encoding="utf-8")
    with pytest.raises(ValueError, match="Guidelines changed"):
        ml.require_frozen(args, manifest)


def test_terminal_controls_removed():
    text = ml.printable("Skill\x1b\x07\r\ntext\tcolumn")
    assert "\x1b" not in text and "\x07" not in text and "\r" not in text
    assert "\n" in text and "\t" in text


def test_end_to_end_blocks_incomplete_export_and_separates_splits(study, monkeypatch):
    args, source = study
    base = ["manual_labeling.py", "--input", str(args.input), "--categories", str(args.categories),
            "--guidelines", str(args.guidelines), "--out", str(args.out)]

    def run(action, *extra):
        monkeypatch.setattr(sys, "argv", base + [action, *extra])
        ml.main()

    with pytest.raises(ValueError, match="pilot annotation"):
        run("freeze")
    with pytest.raises(FileNotFoundError):
        run("label", "--annotator", "Gegee", "--split", "evaluation")
    for member in args.members:
        answers = iter(["testing", ""] * 2)
        monkeypatch.setattr("builtins.input", lambda prompt: next(answers))
        run("label", "--annotator", member, "--split", "pilot")
        if member == "Gegee":
            with pytest.raises(ValueError, match="pilot annotation"):
                run("freeze", "--annotator", "Gegee")
    run("freeze")
    with pytest.raises(ValueError, match="All annotations"):
        run("export")
    assert not (args.out / "evaluation_labels.jsonl").exists()
    for member in args.members:
        answers = iter(["testing", ""] * 2)
        run("label", "--annotator", member, "--split", "evaluation")
    run("export")
    evaluation = [json.loads(line) for line in (args.out / "evaluation_labels.jsonl").read_text().splitlines()]
    pilot = [json.loads(line) for line in (args.out / "pilot_labels.jsonl").read_text().splitlines()]
    assert len(evaluation) == 6 and len(pilot) == 6
    assert not {row["content_hash"] for row in evaluation}.intersection(row["content_hash"] for row in pilot)
    assert all(row["split"] == "evaluation" for row in evaluation)
    assert {row["annotator"] for row in evaluation} == set(args.members)
    report = ml.read_json(args.out / "annotation_report.json")
    assert report["annotator_count"] == 3
    assert report["assignment_counts"] == {"Gegee": 4, "Aiden": 4, "Carson": 4}


def test_unknown_annotator_and_changed_owner_rejected(study):
    args, source = study
    with pytest.raises(ValueError, match="Unknown annotator"):
        ml.load_study(args, source, ["testing", "other"], "SomeoneElse")
    manifest, rows = ml.load_study(args, source, ["testing", "other"], "Gegee")
    rows[0]["annotator"] = "Aiden"
    ml.save_annotations(ml.annotation_path(args.out, "Gegee"), rows)
    with pytest.raises(ValueError, match="Annotator name changed"):
        ml.load_study(args, source, ["testing", "other"])


def test_assignment_requires_balanced_counts_and_safe_names(study):
    args, source = study
    manifest, rows = ml.load_study(args, source, ["testing", "other"])
    args.out = args.out.parent / "another_team"
    args.members = ["a", "b", "c", "d"]
    with pytest.raises(ValueError, match="divide evenly"):
        ml.create_assignments(args, source, manifest)
    args.members = ["Aiden", "aiden", "Carson"]
    with pytest.raises(ValueError, match="unique annotator"):
        ml.create_assignments(args, source, manifest)
    args.members = ["../outside", "Aiden", "Carson"]
    with pytest.raises(ValueError, match="Annotator names"):
        ml.create_assignments(args, source, manifest)
    assert not (args.out / "selection.json").exists()


def make_legacy(study):
    args, source = study
    manifest, rows = ml.load_study(args, source, ["testing", "other"])
    legacy = args.out.parent / "solo"
    legacy.mkdir()
    manifest.pop("format_version")
    manifest.pop("annotators")
    manifest["annotator"] = "GegeeTs"
    manifest["selection"] = [{key: value for key, value in item.items() if key != "annotator"} for item in manifest["selection"]]
    ml.write_json(legacy / "selection.json", manifest)
    old_fields = [field for field in ml.FIELDS if field != "annotator"]
    with (legacy / "annotations.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=old_fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    args.from_solo = legacy
    args.out = args.out.parent / "migrated_team"
    return args, source, legacy, rows


def test_migration_reuses_selection_and_preserves_originals(study):
    args, source, legacy, rows = make_legacy(study)
    original = {file.name: file.read_bytes() for file in legacy.iterdir()}
    ml.assign_existing(args, source)
    manifest, migrated = ml.load_study(args, source, ["testing", "other"])
    assert {(row["content_hash"], row["split"]) for row in migrated} == {(row["content_hash"], row["split"]) for row in rows}
    assert original == {file.name: file.read_bytes() for file in legacy.iterdir()}
    assert all(row["status"] == "pending" for row in migrated)


def test_migration_never_discards_existing_labels(study):
    args, source, legacy, rows = make_legacy(study)
    with (legacy / "annotations.csv").open(encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)
        old_fields, saved = reader.fieldnames, list(reader)
    saved[0].update(labels="testing", status="done")
    with (legacy / "annotations.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=old_fields)
        writer.writeheader()
        writer.writerows(saved)
    before = (legacy / "annotations.csv").read_bytes()
    with pytest.raises(ValueError, match="saved work"):
        ml.assign_existing(args, source)
    assert (legacy / "annotations.csv").read_bytes() == before
    assert not args.out.exists()
