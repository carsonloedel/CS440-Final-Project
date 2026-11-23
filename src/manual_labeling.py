"""Prepare, label, and export a team human reference dataset for issue #7."""

import argparse
import csv
import hashlib
import io
import json
import random
import re
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent.parent
FIELDS = ["content_hash", "split", "annotator", "name", "labels", "notes", "status"]


def annotation_path(directory, annotator):
    if not re.fullmatch(r"[A-Za-z0-9_-]+", annotator):
        raise ValueError("Annotator names may contain only letters, digits, - and _")
    return directory / f"annotations_{annotator.lower()}.csv"


def resolve_annotator(manifest, name):
    if not name:
        raise ValueError("Specify your name with --annotator Gegee, Aiden, or Carson")
    matches = [member for member in manifest["annotators"] if member.lower() == name.lower()]
    if not matches:
        raise ValueError(f"Unknown annotator. Choose from {manifest['annotators']}")
    return matches[0]


def digest(value):
    text = json.dumps(value, ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def save_annotations(path, rows):
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=FIELDS)
    writer.writeheader()
    writer.writerows(rows)
    temporary = path.with_suffix(".csv.tmp")
    temporary.write_bytes(buffer.getvalue().encode("utf-8"))
    temporary.replace(path)


def read_source(path):
    with path.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        if not {"content_hash", "name", "description", "content"}.issubset(reader.fieldnames or []):
            raise ValueError("Source CSV is missing required columns")
        rows = list(reader)
    hashes = [row["content_hash"] for row in rows]
    if not rows or len(hashes) != len(set(hashes)):
        raise ValueError("Source sample must contain unique, nonempty skill rows")
    for row in rows:
        for key in ("name", "description", "content"):
            if row[key] is None:
                raise ValueError("Source CSV has an incomplete row")
            row[key] = row[key].replace("\r\n", "\n").replace("\r", "\n")
        row["content"] = row["content"].replace("\ufeff", "").replace("\x00", "").strip()
        actual = hashlib.sha256(row["content"].encode("utf-8")).hexdigest()
        if actual != row["content_hash"]:
            raise ValueError(f"Content hash mismatch for {row['name']}")
    return rows


def source_digest(rows):
    return digest(sorted([
        [row[key] for key in ("content_hash", "name", "description", "content")]
        for row in rows
    ]))


def parse_labels(text, allowed, notes=""):
    labels = [value.strip() for value in text.split(";") if value.strip()]
    if not labels or len(labels) != len(set(labels)):
        raise ValueError("Enter one or more unique category ids separated by semicolons")
    unknown = set(labels) - set(allowed)
    if unknown:
        raise ValueError(f"Unknown categories: {sorted(unknown)}")
    if "other" in labels and len(labels) != 1:
        raise ValueError("other must be used alone")
    if len(labels) >= 3 and not notes.strip():
        raise ValueError("Explain three or more main-purpose labels in notes")
    return sorted(labels)


def require_new_setup(args):
    paths = [args.out / "selection.json", args.out / "annotations.csv", args.out / "frozen_guidelines.json"]
    paths += list(args.out.glob("annotations_*.csv"))
    if any(path.exists() for path in paths):
        raise ValueError("Labeling setup already exists; use label, review, or check to resume")


def create_assignments(args, source, manifest):
    require_new_setup(args)
    members = args.members
    if not members or len({member.lower() for member in members}) != len(members):
        raise ValueError("Provide unique annotator names")
    for member in members:
        annotation_path(args.out, member)
    selection = []
    for split in ("pilot", "evaluation"):
        subset = [item for item in manifest["selection"] if item["split"] == split]
        if not subset or len(subset) % len(members):
            raise ValueError("Pilot and evaluation counts must each divide evenly among annotators")
        selection.extend({**item, "annotator": members[index % len(members)]}
                         for index, item in enumerate(subset))
    manifest = {key: value for key, value in manifest.items() if key != "annotator"}
    manifest.update(
        format_version=2, annotators=members, selection=selection,
        method="One assigned human annotator per skill; no independently double-labeled overlap. Prior-run exclusion is conservative.",
    )
    by_hash = {row["content_hash"]: row for row in source}
    if len({item["content_hash"] for item in selection}) != len(selection):
        raise ValueError("Selection contains duplicate skill identifiers")
    annotations = [
        {**item, "name": by_hash[item["content_hash"]]["name"], "labels": "", "notes": "", "status": "pending"}
        for item in selection
    ]
    args.out.mkdir(parents=True, exist_ok=True)
    write_json(args.out / "selection.json", manifest)
    for member in members:
        assigned = [row for row in annotations if row["annotator"] == member]
        save_annotations(annotation_path(args.out, member), assigned)
        pilot = sum(row["split"] == "pilot" for row in assigned)
        print(f"{member}: {len(assigned)} skills ({pilot} pilot + {len(assigned) - pilot} evaluation)")


def prepare(args, source):
    require_new_setup(args)
    if not args.exclude_results:
        raise ValueError("Pass --exclude-results for the prior development run")
    if not 0 < args.pilot < args.total or args.taxonomy_review < 0:
        raise ValueError("Require 0 < pilot < total and a nonnegative taxonomy review count")

    # Reconstruct the documented pandas sample on the original source order.
    frame = pd.DataFrame(source)
    reviewed = set(frame.sample(args.taxonomy_review, random_state=args.taxonomy_seed)["content_hash"])
    prior_run = set()
    for path in args.exclude_results:
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                prior_run.add(json.loads(line)["content_hash"])
    excluded = reviewed | prior_run
    source_ids = {row["content_hash"] for row in source}
    if excluded - source_ids:
        raise ValueError("An exclusion is not present in the source sample")
    eligible = sorted(source_ids - excluded)
    if len(eligible) < args.total:
        raise ValueError(f"Only {len(eligible)} eligible skills remain")
    chosen = random.Random(args.seed).sample(eligible, args.total)
    selected = [
        {"content_hash": value, "split": "pilot" if index < args.pilot else "evaluation"}
        for index, value in enumerate(chosen)
    ]
    manifest = {
        "source_name": args.input.name,
        "source_digest": source_digest(source),
        "seed": args.seed,
        "pilot_count": args.pilot,
        "evaluation_count": args.total - args.pilot,
        "taxonomy_review_recipe": {"count": args.taxonomy_review, "pandas_random_state": args.taxonomy_seed},
        "excluded_taxonomy_review": sorted(reviewed),
        "excluded_prior_run": sorted(prior_run),
        "selection": selected,
    }
    create_assignments(args, source, manifest)


def assign_existing(args, source):
    """Reuse a blank solo selection without modifying its original files."""
    require_new_setup(args)
    if args.out.resolve() == args.from_solo.resolve():
        raise ValueError("Choose a separate team output directory")
    manifest = read_json(args.from_solo / "selection.json")
    if manifest.get("format_version") == 2:
        raise ValueError("The source setup already contains team assignments")
    if manifest["source_digest"] != source_digest(source):
        raise ValueError("The source sample changed")
    if (args.from_solo / "frozen_guidelines.json").exists():
        raise ValueError("Solo study is already frozen; original files are preserved")
    with (args.from_solo / "annotations.csv").open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        if reader.fieldnames != [field for field in FIELDS if field != "annotator"]:
            raise ValueError("Unexpected solo annotation columns")
        annotations = list(reader)
    expected = {item["content_hash"]: item["split"] for item in manifest["selection"]}
    actual = [row["content_hash"] for row in annotations]
    if len(actual) != len(set(actual)) or set(actual) != set(expected):
        raise ValueError("Solo annotations have missing, duplicate, or unexpected skills")
    if any(row["split"] != expected[row["content_hash"]] for row in annotations):
        raise ValueError("A solo pilot/evaluation split was changed")
    if any(row["status"] != "pending" or row["labels"].strip() or row["notes"].strip() for row in annotations):
        raise ValueError("Solo annotations contain saved work. Originals are preserved; migrate their authorship explicitly before assigning.")
    manifest["migration"] = {
        "source_selection_digest": digest(manifest),
        "source_annotator": manifest.get("annotator"),
        "note": "Reused the blank solo selection; originals remain unchanged.",
    }
    create_assignments(args, source, manifest)


def load_study(args, source, allowed, annotator=None):
    manifest = read_json(args.out / "selection.json")
    if manifest.get("format_version") != 2:
        raise ValueError("Use assign --from-solo to create team files from a blank solo setup")
    if source_digest(source) != manifest["source_digest"]:
        raise ValueError("The source sample changed; use the original sample")
    members = manifest["annotators"] if annotator is None else [resolve_annotator(manifest, annotator)]
    annotations = []
    for member in members:
        with annotation_path(args.out, member).open(encoding="utf-8-sig", newline="") as file:
            reader = csv.DictReader(file)
            if reader.fieldnames != FIELDS:
                raise ValueError("Annotation CSV columns were changed")
            assigned = list(reader)
        if any(row["annotator"] != member for row in assigned):
            raise ValueError(f"Annotator name changed in {member}'s file")
        annotations.extend(assigned)
    expected = {item["content_hash"]: item for item in manifest["selection"] if item["annotator"] in members}
    actual = [row["content_hash"] for row in annotations]
    if len(actual) != len(set(actual)) or set(actual) != set(expected):
        raise ValueError("Annotations have missing, duplicate, or unexpected skills")
    for row in annotations:
        item = expected[row["content_hash"]]
        if row["split"] != item["split"] or row["annotator"] != item["annotator"]:
            raise ValueError("A skill's split or assigned annotator was changed")
        if row["status"] not in ("pending", "uncertain", "done"):
            raise ValueError("Unknown annotation status")
        if row["labels"].strip() or row["status"] == "done":
            parse_labels(row["labels"], allowed, row["notes"])
    order = {item["content_hash"]: index for index, item in enumerate(manifest["selection"])}
    return manifest, sorted(annotations, key=lambda row: order[row["content_hash"]])


def require_frozen(args, manifest):
    frozen = read_json(args.out / "frozen_guidelines.json")
    if frozen["selection_digest"] != digest(manifest):
        raise ValueError("The frozen selection was changed")
    if frozen["taxonomy_text"] != args.categories.read_text(encoding="utf-8"):
        raise ValueError("Taxonomy changed after freezing")
    if frozen["guidelines_text"] != args.guidelines.read_text(encoding="utf-8"):
        raise ValueError("Guidelines changed after freezing")
    return frozen


def printable(text):
    # Skill text is untrusted data, not terminal control sequences or commands.
    return "".join(character for character in text if character.isprintable() or character in "\n\t")


def label(args, source, manifest, annotations, categories):
    member = resolve_annotator(manifest, args.annotator)
    if any(row["annotator"] != member for row in annotations):
        raise ValueError("Labeling must load only your assigned annotation file")
    if args.split == "evaluation":
        require_frozen(args, manifest)
    elif (args.out / "frozen_guidelines.json").exists():
        raise ValueError("Pilot is frozen; evaluation labeling is the next step")
    allowed = [item["id"] for item in categories]
    target_status = "uncertain" if args.action == "review" else "pending"
    tasks = [row for row in annotations if row["split"] == args.split and row["status"] == target_status]
    by_hash = {row["content_hash"]: row for row in source}
    print(f"{member}: {len(tasks)} {target_status} skills. Enter q to stop; saved work resumes next time.")
    for index, annotation in enumerate(tasks, 1):
        skill = by_hash[annotation["content_hash"]]
        print(f"\n--- {args.split}: {index}/{len(tasks)} ---")
        print(printable(f"Name: {skill['name']}\nDescription: {skill['description']}\n\n{skill['content']}"))
        print("\nCategories:")
        for item in categories:
            print(f"  {item['id']}: {item['description'].strip()}")
        while True:
            answer = input("\nCategory ids separated by ; | ? = uncertain | q = save and quit: ").strip()
            if answer.lower() == "q":
                return
            notes = input("Notes (required for uncertain cases or 3+ labels): ").strip()
            if answer == "?":
                if not notes:
                    print("Add a note explaining the uncertainty.")
                    continue
                annotation.update(labels="", notes=notes, status="uncertain")
                break
            try:
                labels = parse_labels(answer, allowed, notes)
            except ValueError as error:
                print(error)
                continue
            annotation.update(labels=";".join(labels), notes=notes, status="done")
            break
        save_annotations(annotation_path(args.out, member), annotations)
        print("Saved.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "assign", "label", "review", "freeze", "check", "export"])
    parser.add_argument("--input", type=Path, default=ROOT / "data/processed/skills_sample_500_seed42.csv")
    parser.add_argument("--categories", type=Path, default=ROOT / "config/categories.yaml")
    parser.add_argument("--guidelines", type=Path, default=ROOT / "data/labels/labeling_guidelines.md")
    parser.add_argument("--out", type=Path, default=ROOT / "data/labels/team")
    parser.add_argument("--from-solo", type=Path, default=ROOT / "data/labels/solo")
    parser.add_argument("--split", choices=["pilot", "evaluation"], default="pilot")
    parser.add_argument("--annotator", help="Your assigned name: Gegee, Aiden, or Carson")
    parser.add_argument("--members", nargs="+", default=["Gegee", "Aiden", "Carson"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--total", type=int, default=300)
    parser.add_argument("--pilot", type=int, default=30)
    parser.add_argument("--taxonomy-review", type=int, default=40)
    parser.add_argument("--taxonomy-seed", type=int, default=2026)
    parser.add_argument("--exclude-results", type=Path, action="append", default=[])
    args = parser.parse_args()
    source = read_source(args.input)
    categories = yaml.safe_load(args.categories.read_text(encoding="utf-8"))["categories"]
    allowed = [item["id"] for item in categories]
    if args.action == "prepare":
        prepare(args, source)
        return
    if args.action == "assign":
        assign_existing(args, source)
        return
    requested = args.annotator if args.action in ("label", "review", "check") else None
    if args.action in ("label", "review") and not requested:
        raise ValueError("Specify your name with --annotator Gegee, Aiden, or Carson")
    manifest, annotations = load_study(args, source, allowed, requested)
    if args.action in ("label", "review"):
        label(args, source, manifest, annotations, categories)
    elif args.action == "check":
        for member in manifest["annotators"]:
            for split in ("pilot", "evaluation"):
                subset = [row for row in annotations if row["split"] == split and row["annotator"] == member]
                if subset:
                    counts = {status: sum(row["status"] == status for row in subset) for status in ("done", "uncertain", "pending")}
                    print(f"{member} {split}: {counts}")
    elif args.action == "freeze":
        if any(row["status"] != "done" for row in annotations if row["split"] == "pilot"):
            raise ValueError("Finish and resolve every pilot annotation before freezing")
        path = args.out / "frozen_guidelines.json"
        if path.exists():
            raise ValueError("Guidelines are already frozen")
        write_json(path, {
            "selection_digest": digest(manifest),
            "taxonomy_text": args.categories.read_text(encoding="utf-8"),
            "guidelines_text": args.guidelines.read_text(encoding="utf-8"),
        })
        print("Guidelines frozen. Evaluation labeling can begin.")
    else:
        frozen = require_frozen(args, manifest)
        if any(row["status"] != "done" for row in annotations):
            raise ValueError("All annotations must be done before exporting")
        for split in ("pilot", "evaluation"):
            records = [
                {"content_hash": row["content_hash"], "name": row["name"],
                    "categories": parse_labels(row["labels"], allowed, row["notes"]),
                 "split": split, "annotator": row["annotator"], "notes": row["notes"]}
                for row in annotations if row["split"] == split
            ]
            with (args.out / f"{split}_labels.jsonl").open("w", encoding="utf-8") as output:
                for record in records:
                    output.write(json.dumps(record, ensure_ascii=False) + "\n")
        write_json(args.out / "annotation_report.json", {
            "annotators": manifest["annotators"], "annotator_count": len(manifest["annotators"]),
            "assignment_counts": {member: sum(row["annotator"] == member for row in annotations) for member in manifest["annotators"]},
            "pilot_count": manifest["pilot_count"], "evaluation_count": manifest["evaluation_count"],
            "selection_digest": digest(manifest), "guidelines_digest": digest(frozen),
            "limitation": "Each skill has one assigned annotator. No independently double-labeled overlap; inter-annotator agreement was not measured.",
        })
        print("Exported separate pilot and evaluation labels. Use only evaluation labels for final scoring.")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError) as error:
        raise SystemExit(str(error))
    except (KeyboardInterrupt, EOFError):
        raise SystemExit("Stopped. Previously saved annotations are preserved.")
