"""Compare multi-label classifier predictions with held-out human labels (issue #8)."""

import argparse
import csv
import hashlib
import io
import json
import platform
import re
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import sklearn
import yaml
from sklearn.metrics import accuracy_score, hamming_loss, precision_recall_fscore_support
from sklearn.preprocessing import MultiLabelBinarizer

ROOT = Path(__file__).resolve().parents[1]
HASH = re.compile(r"[0-9a-f]{64}")


def file_info(path):
    path = Path(path)
    return {"file": str(path.resolve()), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def load_categories(path):
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8-sig"))
    if not isinstance(data, dict) or not isinstance(data.get("categories"), list):
        raise ValueError("Taxonomy must contain a categories list")
    categories = [row.get("id") if isinstance(row, dict) else None for row in data["categories"]]
    if len(categories) < 2 or any(not isinstance(cat, str) or not cat for cat in categories):
        raise ValueError("Taxonomy needs at least two nonempty category IDs")
    if len(set(categories)) != len(categories):
        raise ValueError("Taxonomy contains duplicate category IDs")
    return categories


def check_hash(value, location):
    if not isinstance(value, str) or HASH.fullmatch(value) is None:
        raise ValueError(f"{location}: content_hash must be a lowercase SHA-256 ID")
    return value


def check_labels(labels, categories, location):
    if not isinstance(labels, list) or not labels:
        raise ValueError(f"{location}: categories must be a nonempty list")
    if any(not isinstance(label, str) for label in labels):
        raise ValueError(f"{location}: category IDs must be strings")
    if len(set(labels)) != len(labels):
        raise ValueError(f"{location}: duplicate category IDs")
    unknown = sorted(set(labels) - set(categories))
    if unknown:
        raise ValueError(f"{location}: unknown categories {unknown}")
    if "other" in labels and len(labels) != 1:
        raise ValueError(f"{location}: other cannot be combined with another category")
    return labels


def load_records(path, categories, reference=False):
    """Read JSONL; reject ambiguity instead of silently dropping or repairing rows."""
    records = {}
    with Path(path).open(encoding="utf-8-sig") as source:
        for line_number, line in enumerate(source, 1):
            if not line.strip():
                continue
            location = f"{path}:{line_number}"
            try:
                row = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"{location}: invalid JSON: {error.msg}") from error
            if not isinstance(row, dict):
                raise ValueError(f"{location}: each row must be a JSON object")
            skill_id = check_hash(row.get("content_hash"), location)
            if skill_id in records:
                raise ValueError(f"{location}: duplicate content_hash {skill_id}")
            if reference:
                if row.get("split") != "evaluation":
                    raise ValueError(f"{location}: reference rows must use split=evaluation; exclude practice skills")
                if "status" in row and row["status"] != "done":
                    raise ValueError(f"{location}: reference annotation is not done")
                check_labels(row.get("categories"), categories, location)
            else:
                status = row.get("status", "ok")  # Keyword predictions have no status field.
                if status not in ("ok", "error"):
                    raise ValueError(f"{location}: prediction status must be ok or error")
                if status == "error":
                    if row.get("categories") not in (None, []):
                        raise ValueError(f"{location}: an error row cannot contain category predictions")
                else:
                    check_labels(row.get("categories"), categories, location)
            records[skill_id] = row
    if not records:
        raise ValueError(f"{path}: no records found")
    if not reference:
        for field in ("run_id", "model"):
            if any(field in row for row in records.values()):
                values = [row.get(field) for row in records.values()]
                if any(not isinstance(value, str) or not value for value in values):
                    raise ValueError(f"{path}: inconsistent or missing {field}")
                if len(set(values)) != 1:
                    raise ValueError(f"{path}: mixed {field} values; evaluate one run per file")
    return records


def verify_selection(reference, path):
    """Require the complete evaluation assignment, excluding development/practice IDs."""
    manifest = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    if not isinstance(manifest, dict) or not isinstance(manifest.get("selection"), list):
        raise ValueError("Selection manifest must contain a selection list")
    seen, evaluation = set(), set()
    for row in manifest["selection"]:
        if not isinstance(row, dict) or row.get("split") not in ("pilot", "evaluation"):
            raise ValueError("Selection rows must use split=pilot or split=evaluation")
        skill_id = check_hash(row.get("content_hash"), str(path))
        if skill_id in seen:
            raise ValueError("Selection manifest contains duplicate content_hash values")
        seen.add(skill_id)
        if row["split"] == "evaluation":
            evaluation.add(skill_id)
    if not evaluation:
        raise ValueError("Selection manifest has no evaluation skills")
    if manifest.get("evaluation_count") != len(evaluation):
        raise ValueError("Selection evaluation_count does not match its assignments")
    if set(reference) != evaluation:
        raise ValueError(
            "Reference labels must match the complete evaluation selection: "
            f"{len(evaluation - set(reference))} missing, {len(set(reference) - evaluation)} unexpected"
        )
    for field in ("excluded_taxonomy_review", "excluded_prior_run"):
        excluded = manifest.get(field, [])
        if not isinstance(excluded, list):
            raise ValueError(f"Selection {field} must be a list")
        if evaluation.intersection(check_hash(value, field) for value in excluded):
            raise ValueError(f"Evaluation selection overlaps {field}")


def evaluate(reference, predictions, categories, allow_incomplete=False):
    """Score every reference ID. Failures stay visible and are never labelled 'other'."""
    if not reference:
        raise ValueError("Reference dataset is empty")
    ids = sorted(reference)
    missing = [skill_id for skill_id in ids if skill_id not in predictions]
    failed = [skill_id for skill_id in ids if skill_id in predictions and predictions[skill_id].get("status", "ok") == "error"]
    if (missing or failed) and not allow_incomplete:
        raise ValueError(
            f"Incomplete predictions: {len(missing)} missing, {len(failed)} failed. "
            "Finish the predictions, or use --allow-incomplete for a diagnostic report."
        )
    encoder = MultiLabelBinarizer(classes=categories)
    truth = encoder.fit_transform([reference[skill_id]["categories"] for skill_id in ids])
    unavailable = set(missing + failed)
    predicted = encoder.transform([
        [] if skill_id in unavailable else predictions[skill_id]["categories"] for skill_id in ids
    ])
    metrics = {}
    for average in ("micro", "macro"):
        precision, recall, f1, _ = precision_recall_fscore_support(
            truth, predicted, average=average, zero_division=0
        )
        metrics.update({f"{average}_precision": float(precision), f"{average}_recall": float(recall), f"{average}_f1": float(f1)})
    metrics["exact_match_accuracy"] = float(accuracy_score(truth, predicted))
    metrics["hamming_loss"] = float(hamming_loss(truth, predicted))
    precision, recall, f1, support = precision_recall_fscore_support(
        truth, predicted, average=None, zero_division=0
    )
    tp = np.sum((truth == 1) & (predicted == 1), axis=0)
    fp = np.sum((truth == 0) & (predicted == 1), axis=0)
    fn = np.sum((truth == 1) & (predicted == 0), axis=0)
    tn = np.sum((truth == 0) & (predicted == 0), axis=0)
    per_category = [
        {"category": category, "precision": float(precision[index]), "recall": float(recall[index]),
         "f1": float(f1[index]), "support": int(support[index]), "tp": int(tp[index]),
         "fp": int(fp[index]), "fn": int(fn[index]), "tn": int(tn[index])}
        for index, category in enumerate(categories)
    ]
    first_prediction = next(iter(predictions.values()), {})
    return {
        "metrics": metrics, "per_category": per_category,
        "coverage": {
            "reference_count": len(ids), "successful_count": len(ids) - len(missing) - len(failed),
            "fraction": (len(ids) - len(missing) - len(failed)) / len(ids),
            "missing_ids": missing, "failed_ids": failed,
            "ignored_extra_count": len(set(predictions) - set(ids)),
        },
        "complete": not missing and not failed,
        "model": first_prediction.get("model"), "run_id": first_prediction.get("run_id"),
    }


def csv_bytes(rows):
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return buffer.getvalue().encode("utf-8")


def save_report(report, output):
    """Use a new folder for each report, preserving earlier experiments."""
    summaries, per_category = [], []
    for name, result in report["classifiers"].items():
        coverage = result["coverage"]
        summaries.append({"classifier": name, "synthetic_demo": report["synthetic_demo"],
                          "complete": result["complete"], "reference_count": coverage["reference_count"],
                          "successful_count": coverage["successful_count"], "coverage": coverage["fraction"],
                          "missing_count": len(coverage["missing_ids"]), "failed_count": len(coverage["failed_ids"]),
                          **result["metrics"]})
        per_category.extend({"classifier": name, **row} for row in result["per_category"])
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    (output / "summary.csv").write_bytes(csv_bytes(summaries))
    (output / "per_category.csv").write_bytes(csv_bytes(per_category))
    (output / "report.json").write_bytes((json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8"))


def demo_data():
    """Four invented examples; never project reference labels or model outputs."""
    categories = ["testing", "debugging", "documentation", "other"]
    truth = [["testing"], ["debugging"], ["testing", "documentation"], ["other"]]
    guesses = [["testing"], ["testing"], ["testing"], ["other"]]
    reference = {f"{index:064x}": {"categories": labels} for index, labels in enumerate(truth, 1)}
    predictions = {f"{index:064x}": {"categories": labels} for index, labels in enumerate(guesses, 1)}
    return categories, reference, {"example_a": predictions, "example_b": reference}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels", type=Path, default=ROOT / "data/labels/team/evaluation_labels.jsonl")
    parser.add_argument("--selection", type=Path, default=ROOT / "data/labels/team/selection.json")
    parser.add_argument("--categories", type=Path, default=ROOT / "config/categories.yaml")
    parser.add_argument("--predictions", action="append", metavar="NAME=JSONL", help="Repeat once per classifier")
    parser.add_argument("--out", type=Path, default=ROOT / "results/evaluation")
    parser.add_argument("--allow-incomplete", action="store_true", help="Diagnostic only: treat missing/failed predictions as empty sets")
    parser.add_argument("--demo", action="store_true", help="Test reports with four invented examples; no model calls")
    args = parser.parse_args(argv)
    try:
        provenance = {}
        if args.demo:
            if args.predictions or args.allow_incomplete:
                raise ValueError("--demo cannot be combined with prediction inputs or --allow-incomplete")
            categories, reference, inputs = demo_data()
        else:
            if not args.predictions or len(args.predictions) < 2:
                raise ValueError("Provide at least two --predictions NAME=JSONL arguments for comparison")
            categories = load_categories(args.categories)
            reference = load_records(args.labels, categories, reference=True)
            verify_selection(reference, args.selection)
            inputs = {}
            prediction_sources = {}
            for argument in args.predictions:
                name, separator, filename = argument.partition("=")
                if not separator or not re.fullmatch(r"[A-Za-z0-9_-]+", name) or not filename:
                    raise ValueError("Use --predictions NAME=JSONL with a simple classifier name")
                if name in inputs:
                    raise ValueError(f"Duplicate classifier name: {name}")
                inputs[name] = load_records(Path(filename), categories)
                prediction_sources[name] = file_info(filename)
            provenance = {"labels": file_info(args.labels), "selection": file_info(args.selection),
                          "taxonomy": file_info(args.categories), "predictions": prediction_sources}
        results = {name: evaluate(reference, rows, categories, args.allow_incomplete) for name, rows in inputs.items()}
        report = {
            "format_version": 1, "created_at": datetime.now(timezone.utc).isoformat(),
            "synthetic_demo": args.demo, "categories": categories,
            "reference_count": len(reference),
            "reference_ids_sha256": hashlib.sha256("\n".join(sorted(reference)).encode("ascii")).hexdigest(),
            "policy": {"matching": "content_hash", "zero_division": 0,
                       "macro_categories": "all taxonomy categories, including zero-support categories",
                       "unavailable_predictions": "empty label sets, diagnostic only" if args.allow_incomplete else "reject incomplete inputs"},
            "versions": {"python": platform.python_version(), "scikit_learn": sklearn.__version__},
            "implementation_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "provenance": provenance, "classifiers": results,
        }
        save_report(report, args.out)
        print("SYNTHETIC DEMO: these scores are not project results." if args.demo else "Scored the complete held-out reference selection.")
        if any(not result["complete"] for result in results.values()):
            print("DIAGNOSTIC: unavailable predictions were counted as empty label sets; inspect coverage.")
        for name, result in results.items():
            metrics, coverage = result["metrics"], result["coverage"]
            print(f"{name}: micro-F1={metrics['micro_f1']:.4f}, macro-F1={metrics['macro_f1']:.4f}, coverage={coverage['successful_count']}/{coverage['reference_count']}")
        print(f"Saved summary.csv, per_category.csv, and report.json to {args.out}")
        return 0
    except (OSError, ValueError, KeyError, TypeError, yaml.YAMLError) as error:
        parser.exit(2, f"Evaluation failed: {error}\n")


if __name__ == "__main__":
    raise SystemExit(main())
