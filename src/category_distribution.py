"""Describe predicted skill categories, overlap, and frequency (issue #9)."""

import argparse
import hashlib
import io
import json
import platform
import textwrap
from collections import Counter
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path

import matplotlib
import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

try:
    from evaluate_classifiers import ROOT, csv_bytes, file_info, load_categories, load_records
    from manual_labeling import read_source
except ImportError:  # Support python -m src.category_distribution as well.
    from src.evaluate_classifiers import ROOT, csv_bytes, file_info, load_categories, load_records
    from src.manual_labeling import read_source


def ids_digest(ids):
    return hashlib.sha256("\n".join(sorted(ids)).encode("ascii")).hexdigest()


def analyse(source_ids, predictions, categories, allow_incomplete=False):
    """Count validated predictions within an explicitly selected source cohort."""
    source_ids = set(source_ids)
    if not source_ids:
        raise ValueError("Source cohort is empty")
    missing = sorted(source_ids - predictions.keys())
    failed = sorted(skill_id for skill_id in source_ids & predictions.keys()
                    if predictions[skill_id].get("status", "ok") == "error")
    if (missing or failed) and not allow_incomplete:
        raise ValueError(
            f"Incomplete predictions: {len(missing)} missing, {len(failed)} failed. "
            "Finish the predictions or use --allow-incomplete for a partial report."
        )
    unavailable = set(missing + failed)
    successful_ids = sorted(source_ids - unavailable)
    if not successful_ids:
        raise ValueError("No successful predictions match the source cohort")
    rows = [predictions[skill_id] for skill_id in successful_ids]
    n = len(rows)
    counts = Counter(category for row in rows for category in row["categories"])
    pairs = Counter(tuple(sorted(pair)) for row in rows for pair in combinations(row["categories"], 2))
    label_counts = Counter(len(row["categories"]) for row in rows)
    multi_label_count = sum(count for size, count in label_counts.items() if size > 1)
    first = rows[0]
    return {
        "categories": categories,
        "complete": not unavailable,
        "coverage": {
            "source_count": len(source_ids), "successful_count": n,
            "successful_percentage": 100 * n / len(source_ids),
            "missing_ids": missing, "failed_ids": failed,
            "ignored_extra_count": len(predictions.keys() - source_ids),
            "source_ids_sha256": ids_digest(source_ids),
            "successful_ids_sha256": ids_digest(successful_ids),
        },
        "denominator": {"description": "Successfully classified source skills", "skill_count": n},
        "category_frequencies": [
            {"category": category, "skill_count": counts[category], "percentage": 100 * counts[category] / n}
            for category in categories
        ],
        "cooccurrence": [
            {"category_a": a, "category_b": b, "skill_count": pairs[tuple(sorted((a, b)))],
             "percentage": 100 * pairs[tuple(sorted((a, b)))] / n}
            for a, b in combinations(categories, 2)
        ],
        "labels_per_skill": [
            {"label_count": size, "skill_count": label_counts[size], "percentage": 100 * label_counts[size] / n}
            for size in range(1, len(categories) + 1)
        ],
        "summary": {
            "total_label_assignments": sum(counts.values()),
            "mean_labels_per_skill": sum(counts.values()) / n,
            "multi_label_skill_count": multi_label_count,
            "multi_label_percentage": 100 * multi_label_count / n,
            "unrepresented_categories": [category for category in categories if counts[category] == 0],
        },
        "model": first.get("model"), "run_id": first.get("run_id"),
    }


def render_summary(report):
    """Describe measured counts without inventing causes or accuracy claims."""
    coverage, summary = report["coverage"], report["summary"]
    n = report["denominator"]["skill_count"]
    title = report["name"].replace("\n", " ").replace("\r", " ")
    lines = ["# Predicted skill category distribution", "", f"Prediction source: {title}", ""]
    if report["synthetic_demo"]:
        lines += ["> SYNTHETIC DEMO: invented examples, not project findings.", ""]
    if not report["complete"]:
        lines += ["> PARTIAL REPORT: percentages describe successful predictions only, not the complete source sample.", ""]
    lines += [
        f"Source skills: {coverage['source_count']}. Successfully classified: {n} "
        f"({coverage['successful_percentage']:.1f}%).",
        f"Missing predictions: {len(coverage['missing_ids'])}. Failed predictions: {len(coverage['failed_ids'])}. "
        f"Predictions outside the selected source: {coverage['ignored_extra_count']} (ignored).", "",
        f"All percentages below use **{n} successfully classified skills** as their denominator.", "",
        "## Category frequencies", "",
        "| Category | Skills | Percentage |", "|---|---:|---:|",
    ]
    ranked = sorted(report["category_frequencies"], key=lambda row: (-row["skill_count"], row["category"]))
    lines += [f"| {row['category']} | {row['skill_count']} | {row['percentage']:.1f}% |" for row in ranked]
    most = [row["category"] for row in ranked if row["skill_count"] == ranked[0]["skill_count"]]
    lines += ["", f"Most frequent predicted category/categories: {', '.join(most)} "
              f"({ranked[0]['skill_count']} skills each, {ranked[0]['percentage']:.1f}%).",
              f"There are {summary['total_label_assignments']} category assignments, averaging "
              f"{summary['mean_labels_per_skill']:.2f} labels per classified skill.",
              f"Multiple categories were assigned to {summary['multi_label_skill_count']}/{n} skills "
              f"({summary['multi_label_percentage']:.1f}%).",
              "Percentages can sum to more than 100% because a skill can belong to several categories."]
    absent = summary["unrepresented_categories"]
    lines += ["No predictions used: " + (", ".join(absent) if absent else "none; every category was represented") + ".",
              "", "## Categories appearing together", ""]
    pairs = sorted((row for row in report["cooccurrence"] if row["skill_count"] >= 2),
                   key=lambda row: (-row["skill_count"], row["category_a"], row["category_b"]))
    if pairs:
        lines += ["Pairs occurring in at least two skills, ordered by frequency (up to ten shown):", ""]
        lines += [f"- {row['category_a']} + {row['category_b']}: {row['skill_count']} skills ({row['percentage']:.1f}%)."
                  for row in pairs[:10]]
        if len(pairs) > 10:
            lines += [f"{len(pairs) - 10} additional recurring pairs are listed in cooccurrence.csv."]
    else:
        lines += ["No category pair occurred in more than one skill."]
    lines += ["", "Each unordered pair is counted once per skill. All pairs, including zero counts, are saved in the CSV.",
              "Common pairs describe overlap in predictions; counts alone do not establish a statistical association.",
              "", "## Interpretation", "",
              "These are classifier assignments, not verified human labels or accuracy measurements.",
              "The findings describe this selected sample; they do not establish the distribution in the entire GitSkills dataset.",
              "Compare classifier distributions only when they use the same source skills and complete prediction coverage.",
              "Keep prediction metadata with final results to document model/prompt or keyword settings.", ""]
    return "\n".join(lines)


def chart_images(report):
    """Create publication-friendly PNGs without opening a desktop plotting window."""
    n = report["denominator"]["skill_count"]
    marker = "SYNTHETIC DEMO" if report["synthetic_demo"] else ("COMPLETE SOURCE" if report["complete"] else "PARTIAL COVERAGE")
    caption = textwrap.fill(f"{marker} | {report['name']} | {n}/{report['coverage']['source_count']} skills classified", 85)
    ranked = sorted(report["category_frequencies"], key=lambda row: (-row["skill_count"], row["category"]))
    figure = Figure(figsize=(11, max(5.5, len(ranked) * 0.42 + 2.3)), layout="constrained")
    FigureCanvasAgg(figure)
    axes = figure.subplots()
    positions = np.arange(len(ranked))
    counts = [row["skill_count"] for row in ranked]
    axes.barh(positions, counts, color="#31688e", height=0.72)
    axes.set_yticks(positions, labels=[row["category"] for row in ranked])
    axes.invert_yaxis()
    axes.set_xlim(0, max(1, max(counts) * 1.36))
    axes.set_xlabel("Number of successfully classified skills")
    axes.set_title("Predicted category frequencies\n" + caption, fontsize=12, pad=16)
    axes.grid(axis="x", color="#dddddd", linewidth=0.6)
    axes.set_axisbelow(True)
    for index, row in enumerate(ranked):
        axes.text(row["skill_count"] + max(0.1, max(counts) * 0.015), index,
                  f"{row['skill_count']} ({row['percentage']:.1f}%)", va="center", fontsize=10)
    for spine in ("top", "right"):
        axes.spines[spine].set_visible(False)
    images = {}
    buffer = io.BytesIO()
    figure.savefig(buffer, format="png", dpi=180)
    images["category_frequencies.png"] = buffer.getvalue()
    figure.clear()

    categories = report["categories"]
    matrix = np.zeros((len(categories), len(categories)), dtype=float)
    np.fill_diagonal(matrix, np.nan)
    indices = {category: index for index, category in enumerate(categories)}
    for row in report["cooccurrence"]:
        a, b = indices[row["category_a"]], indices[row["category_b"]]
        matrix[a, b] = matrix[b, a] = row["skill_count"]
    limit = max(1, max(row["skill_count"] for row in report["cooccurrence"]))
    figure = Figure(figsize=(max(9, len(categories) * 0.85), max(8, len(categories) * 0.8)), layout="constrained")
    FigureCanvasAgg(figure)
    axes = figure.subplots()
    cmap = matplotlib.colormaps["Blues"].with_extremes(bad="#eeeeee")
    heatmap = axes.imshow(np.ma.masked_invalid(matrix), cmap=cmap, vmin=0, vmax=limit)
    axes.set_xticks(range(len(categories)), labels=categories, rotation=45, ha="right")
    axes.set_yticks(range(len(categories)), labels=categories)
    axes.set_title("Predicted category co-occurrence\n" + caption, fontsize=12, pad=18)
    for a in range(len(categories)):
        for b in range(len(categories)):
            if a != b:
                axes.text(b, a, str(int(matrix[a, b])), ha="center", va="center",
                          color="white" if matrix[a, b] > limit * 0.55 else "#222222", fontsize=9)
    figure.colorbar(heatmap, ax=axes, shrink=0.8, label="Skills assigned both categories (diagonal omitted)")
    buffer = io.BytesIO()
    figure.savefig(buffer, format="png", dpi=180)
    images["cooccurrence.png"] = buffer.getvalue()
    figure.clear()
    return images


def save_report(report, output):
    output = Path(output)
    if output.exists():
        raise ValueError(f"Output folder already exists: {output}. Choose a new --out folder.")
    artifacts = {
        "category_frequencies.csv": csv_bytes(report["category_frequencies"]),
        "cooccurrence.csv": csv_bytes(report["cooccurrence"]),
        "labels_per_skill.csv": csv_bytes(report["labels_per_skill"]),
        "summary.md": render_summary(report).encode("utf-8"),
        "report.json": (json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8"),
        **chart_images(report),
    }
    output.mkdir(parents=True, exist_ok=False)
    for filename, content in artifacts.items():
        (output / filename).write_bytes(content)


def demo_data():
    categories = ["testing", "documentation", "development", "other", "security"]
    labels = [["testing"], ["testing", "documentation"], ["testing", "documentation"],
              ["development", "documentation"], ["other"], ["development"]]
    predictions = {f"{index:064x}": {"categories": assigned} for index, assigned in enumerate(labels, 1)}
    return categories, set(predictions), predictions


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, help="Source skills CSV; defaults to the processed 500-skill sample")
    parser.add_argument("--predictions", type=Path, help="Predictions JSONL; defaults to the keyword classifier output")
    parser.add_argument("--categories", type=Path, default=ROOT / "config/categories.yaml")
    parser.add_argument("--name", help="Display label for these predictions; defaults to the prediction filename")
    parser.add_argument("--out", type=Path, default=ROOT / "results/category_distribution")
    parser.add_argument("--allow-incomplete", action="store_true", help="Describe only successful predictions and mark the report partial")
    parser.add_argument("--demo", action="store_true", help="Use six invented examples; no project data or model calls")
    args = parser.parse_args(argv)
    try:
        if args.demo:
            if args.source or args.predictions or args.allow_incomplete or args.name:
                raise ValueError("--demo cannot be combined with source/prediction/name overrides or --allow-incomplete")
            categories, source_ids, predictions = demo_data()
            name, provenance = "Invented example predictions", {}
        else:
            source = args.source or ROOT / "data/processed/skills_sample_500_seed42.csv"
            prediction_path = args.predictions or ROOT / "results/keyword_classification.jsonl"
            categories = load_categories(args.categories)
            source_ids = {row["content_hash"] for row in read_source(source)}
            predictions = load_records(prediction_path, categories)
            name = args.name or prediction_path.stem
            provenance = {"source": file_info(source), "predictions": file_info(prediction_path),
                          "taxonomy": file_info(args.categories)}
        report = analyse(source_ids, predictions, categories, args.allow_incomplete)
        report.update({
            "format_version": 1, "created_at": datetime.now(timezone.utc).isoformat(),
            "name": name, "synthetic_demo": args.demo, "label_type": "classifier_predictions",
            "provenance": provenance,
            "policy": {"matching": "content_hash", "percentage_denominator": "successful source predictions",
                       "unavailable_predictions": "excluded and marked partial" if args.allow_incomplete else "reject",
                       "cooccurrence": "each unordered category pair counted once per skill"},
            "versions": {"python": platform.python_version(), "matplotlib": matplotlib.__version__, "numpy": np.__version__},
            "implementation_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        })
        save_report(report, args.out)
        if args.demo:
            print("SYNTHETIC DEMO: invented examples, not project findings.")
        elif not report["complete"]:
            print("PARTIAL REPORT: percentages describe successful predictions only.")
        print(f"Classified coverage: {report['coverage']['successful_count']}/{report['coverage']['source_count']} source skills.")
        print(f"Saved three CSVs, two PNG charts, summary.md, and report.json to {args.out}")
        return 0
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.exit(2, f"Category distribution failed: {error}\n")


if __name__ == "__main__":
    raise SystemExit(main())
