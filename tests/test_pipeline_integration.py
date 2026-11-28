"""Exercise the complete file workflow with invented data and a fake model."""

import csv
import json
import sqlite3
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import ai_classifier as ai
import category_distribution as distribution
import error_analysis
import evaluate_classifiers as evaluation
import keyword_classifier as keyword
import skill_extraction as extraction


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def write_jsonl(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def test_extraction_to_reports_with_mocked_ai(tmp_path, monkeypatch):
    expected = {
        "test-only": ["testing"],
        "docs-only": ["documentation"],
        "combined": ["testing", "documentation"],
        "unmatched": ["other"],
    }
    descriptions = {
        "test-only": "Run pytest to verify application behavior.",
        "docs-only": "Write a readme guide; mention pytest as a supporting example.",
        "combined": "Run pytest and maintain the readme guide together.",
        "unmatched": "A placeholder whose specific purpose is deliberately unclear.",
    }
    database = tmp_path / "fixture.db"
    with sqlite3.connect(database) as connection:
        connection.execute(
            "CREATE TABLE artifacts (path TEXT, content TEXT, dedup_primary INTEGER, "
            "content_fetched INTEGER, content_sha_ok INTEGER)"
        )
        rows = []
        for name, description in descriptions.items():
            content = f"---\nname: {name}\ndescription: {description}\n---\n\n# Example\n{description}"
            rows.append((f"skills/{name}/SKILL.md", content, 1, 1, 1))
        rows += [
            ("duplicate/SKILL.md", rows[0][1].replace("\n", "\r\n"), 1, 1, 1),
            ("empty/SKILL.md", "", 1, 1, 1),
            ("ignored/SKILL.md", rows[1][1], 0, 1, 1),
        ]
        connection.executemany("INSERT INTO artifacts VALUES (?, ?, ?, ?, ?)", rows)

    def run(module, *arguments):
        monkeypatch.setattr(sys, "argv", [module.__name__, *map(str, arguments)])
        return module.main()

    processed = tmp_path / "processed"
    run(extraction, "--db", database, "--out-dir", processed,
        "--sample-size", 4, "--seed", 42, "--format", "both")
    source = processed / "skills_sample_4_seed42.csv"
    exported = read_jsonl(processed / "skills_sample_4_seed42.jsonl")
    extraction_report = read_json(processed / "skills_sample_4_seed42_report.json")
    assert extraction_report["dedup_primary_rows"] == 6
    assert extraction_report["records_written"] == 4
    assert extraction_report["dropped"] == {
        "duplicate_after_normalisation": 1, "content_empty": 1,
    }
    with source.open(encoding="utf-8", newline="") as handle:
        assert list(csv.DictReader(handle)) == exported
    assert {row["name"] for row in exported} == set(expected)

    taxonomy = ROOT / "config/categories.yaml"
    categories = evaluation.load_categories(taxonomy)
    keywords_path = tmp_path / "keywords.yaml"
    words = {category: [] for category in categories}
    words.update(testing=["pytest"], documentation=["readme"])
    keywords_path.write_text(yaml.safe_dump({"keywords": words}), encoding="utf-8")
    keyword_output = tmp_path / "keyword.jsonl"
    run(keyword, "--input", source, "--keywords", keywords_path,
        "--min-matches", 1, "--output", keyword_output)

    config = yaml.safe_load((ROOT / "config/ai_classifier.yaml").read_text(encoding="utf-8"))
    config.update(model="fixture-model", attempts=2, timeout_seconds=1)
    config_path = tmp_path / "ai.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    chat_calls = []

    def fake_request(base, route, payload=None, timeout=30):
        if route == "/api/tags":
            return {"models": [{"name": "fixture-model", "digest": "fixture-digest"}]}
        if route == "/api/version":
            return {"version": "fixture-version"}
        assert route == "/api/chat"
        skill = json.loads(payload["messages"][1]["content"])
        name = skill["name"]
        chat_calls.append(name)
        content = json.dumps({"categories": expected[name], "explanation": "Preset fixture response."})
        if name == "docs-only" and chat_calls.count(name) == 1:
            content = "invalid JSON on the first attempt"
        return {"done": True, "done_reason": "stop", "message": {"content": content}}

    def block_network(*args, **kwargs):
        pytest.fail("This integration test must never contact a model server")

    monkeypatch.setattr(ai, "request_json", fake_request)
    monkeypatch.setattr(ai.urllib.request, "urlopen", block_network)
    monkeypatch.setattr(ai.time, "sleep", lambda seconds: None)
    ai_output = tmp_path / "ai.jsonl"
    assert run(ai, "--input", source, "--config", config_path,
               "--categories", taxonomy, "--limit", 0, "--output", ai_output) == 0
    ai_records = read_jsonl(ai_output)
    assert len(chat_calls) == 5
    assert all(row["status"] == "ok" for row in ai_records)
    assert next(row for row in ai_records if row["name"] == "docs-only")["attempts"] == 2
    assert read_json(ai_output.with_suffix(".meta.json"))["selected_content_hashes"] == [
        row["content_hash"] for row in exported
    ]

    labels = tmp_path / "labels.jsonl"
    write_jsonl(labels, [
        {"content_hash": row["content_hash"], "name": row["name"],
         "categories": expected[row["name"]], "split": "evaluation"}
        for row in exported
    ])
    selection = tmp_path / "selection.json"
    selection.write_text(json.dumps({"evaluation_count": 4, "selection": [
        {"content_hash": row["content_hash"], "split": "evaluation"}
        for row in exported
    ]}), encoding="utf-8")
    evaluation_out = tmp_path / "evaluation"
    assert run(evaluation, "--labels", labels, "--selection", selection,
               "--categories", taxonomy, "--predictions", f"ai={ai_output}",
               "--predictions", f"keyword={keyword_output}", "--out", evaluation_out) == 0
    scored = read_json(evaluation_out / "report.json")["classifiers"]
    assert scored["ai"]["metrics"]["micro_f1"] == 1
    assert scored["ai"]["metrics"]["macro_f1"] == pytest.approx(3 / len(categories))
    assert scored["keyword"]["metrics"]["micro_f1"] == pytest.approx(10 / 11)
    assert scored["keyword"]["metrics"]["exact_match_accuracy"] == 0.75
    assert scored["keyword"]["metrics"]["hamming_loss"] == pytest.approx(1 / (4 * len(categories)))
    for filename in ["summary.csv", "per_category.csv", "report.json"]:
        assert (evaluation_out / filename).stat().st_size > 0

    for name, predictions in [("ai", ai_output), ("keyword", keyword_output)]:
        output = tmp_path / f"distribution_{name}"
        assert run(distribution, "--source", source, "--predictions", predictions,
                   "--categories", taxonomy, "--name", name, "--out", output) == 0
        report = read_json(output / "report.json")
        assert report["coverage"]["successful_count"] == 4
        frequencies = {row["category"]: row["skill_count"] for row in report["category_frequencies"]}
        assert frequencies["testing"] == (2 if name == "ai" else 3)
        assert frequencies["documentation"] == 2
        assert frequencies["other"] == 1
        for filename in ["category_frequencies.csv", "cooccurrence.csv", "labels_per_skill.csv", "summary.md"]:
            assert (output / filename).stat().st_size > 0
        for filename in ["category_frequencies.png", "cooccurrence.png"]:
            assert (output / filename).read_bytes().startswith(b"\x89PNG\r\n\x1a\n")

    errors_out = tmp_path / "errors"
    assert run(error_analysis, "--labels", labels, "--selection", selection,
               "--categories", taxonomy, "--ai", ai_output,
               "--keyword", keyword_output, "--out", errors_out) == 0
    errors = read_json(errors_out / "error_analysis.json")
    assert errors["totals"]["ai"] == {"false_positives": 0, "false_negatives": 0}
    assert errors["totals"]["keyword"] == {"false_positives": 1, "false_negatives": 0}
    assert len(errors["comparison"]["ai_better"]) == 1
    assert errors["comparison"]["ai_better"][0]["name"] == "docs-only"
    with (errors_out / "errors.csv").open(encoding="utf-8", newline="") as handle:
        assert len(list(csv.DictReader(handle))) == 8
    assert (errors_out / "error_analysis.md").stat().st_size > 0
