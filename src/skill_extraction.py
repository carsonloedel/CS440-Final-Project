"""
Code drafted using Claude
Extract unique SKILL.md files from the GitSkills SQLite database and prepare
a reproducible sample for classification.

Pipeline
--------
1. Load rows with dedup_primary = 1 (one row per unique content).
2. Drop rows with missing / empty / invalid content.
3. Fill in missing name / description (parse YAML frontmatter, then path).
4. Compute a SHA-256 content hash and drop any residual duplicates.
5. Draw a seeded random sample (default 500), or keep everything with --no-sample.
6. Export to CSV and/or JSONL, plus a small JSON report of what was dropped.

Usage
-----
    python prepare_skills.py
    python prepare_skills.py --sample-size 500 --seed 42 --format jsonl
    python prepare_skills.py --no-sample          # write all valid unique skills
    python prepare_skills.py --db path/to/agent_skills_sample.db --out-dir out/
"""

import argparse
import csv
import hashlib
import json
import os
import random
import re
import sqlite3
from collections import Counter
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DB = PROJECT_ROOT / "data" / "raw" / "agent_skills_sample.db"
DEFAULT_OUT_DIR = PROJECT_ROOT / "data" / "processed"

MIN_CONTENT_CHARS = 50  # shorter than this is not a meaningful skill

# content_sha_ok (retrieval bookkeeping): 1 = downloaded bytes reproduce file_sha,
# 2 = repaired via the blob API. Anything else (0 / NULL) is unverified.
VERIFIED_SHA_VALUES = (1, 2)

FRONTMATTER_RE = re.compile(r"\A\ufeff?---\s*\r?\n(.*?)\r?\n---\s*(?:\r?\n|\Z)", re.DOTALL)

# Only these fields are written to the output files. Other fields (sources, repo,
# path, ...) are kept in memory for the report but not exported.
OUTPUT_FIELDS = ["name", "description", "content", "content_hash"]


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def clean_text(value):
    """Return a stripped string, or None if the value is missing/blank."""
    if value is None:
        return None
    if isinstance(value, bytes):
        value = value.decode("utf-8", errors="replace")
    value = str(value).strip()
    return value or None


def normalise_content(content):
    """Normalise line endings and strip BOM / NUL bytes so hashes are stable."""
    content = content.replace("\r\n", "\n").replace("\r", "\n")
    content = content.replace("\ufeff", "").replace("\x00", "")
    return content.strip()


def content_problem(content):
    """Return a reason string if content is unusable, else None."""
    if content is None:
        return "content_null"
    if not isinstance(content, str):
        return "content_not_text"
    if not content.strip():
        return "content_empty"
    if "\x00" in content:
        return "content_has_nul_bytes"
    if len(content.strip()) < MIN_CONTENT_CHARS:
        return "content_too_short"
    # Many replacement characters => binary / mis-decoded data
    if content.count("\ufffd") > max(5, len(content) * 0.01):
        return "content_garbled"
    return None


def parse_frontmatter(content):
    """Return (dict, is_valid) from the frontmatter block at the top of content.

    Minimal parser (no YAML dependency) for the `name` and `description` keys.
    Handles quoted values, plain multi-line values, and block scalars
    (`>`, `>-`, `|`, `|-`).
    """
    match = FRONTMATTER_RE.match(content)
    if not match:
        return {}, False

    lines = match.group(1).splitlines()
    data = {}
    i = 0
    while i < len(lines):
        m = re.match(r"^(name|description)\s*:\s*(.*)$", lines[i], re.IGNORECASE)
        i += 1
        if not m:
            continue
        key, value = m.group(1).lower(), m.group(2).strip()

        # Gather indented continuation lines belonging to this key
        continuation = []
        while i < len(lines) and (not lines[i].strip() or lines[i][:1] in (" ", "\t")):
            continuation.append(lines[i].strip())
            i += 1
        continuation = [c for c in continuation if c]

        if re.fullmatch(r"[>|][+-]?", value):  # block scalar
            value = " ".join(continuation)
        elif continuation:  # plain / quoted scalar wrapped over several lines
            value = " ".join([value] + continuation)

        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        data[key] = value
    return data, bool(data)


def name_from_path(path):
    """Use the skill's parent directory name (e.g. 'foo/bar/SKILL.md' -> 'bar')."""
    if not path:
        return None
    parts = [p for p in re.split(r"[\\/]", path) if p]
    if len(parts) >= 2:
        return parts[-2]
    return None


def first_heading(content):
    m = re.search(r"^\s*#\s+(.+?)\s*$", content, re.MULTILINE)
    return m.group(1).strip() if m else None


def relative_path(path):
    """Path relative to the project root (falls back to the cwd), POSIX-style."""
    path = Path(path).resolve()
    try:
        return path.relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return Path(os.path.relpath(path)).as_posix()


def sha256(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# --------------------------------------------------------------------------- #
# Extraction
# --------------------------------------------------------------------------- #
def load_rows(conn):
    conn.row_factory = sqlite3.Row
    cols = {r["name"] for r in conn.execute("PRAGMA table_info(artifacts)")}
    wanted = [
        "repo_full_name", "path", "location_class", "file_sha", "content",
        "content_fetched", "frontmatter_valid", "name", "description",
        "sibling_count", "has_scripts", "has_references", "content_sha_ok",
    ]
    select = ", ".join(c if c in cols else f"NULL AS {c}" for c in wanted)
    return conn.execute(
        f"SELECT {select} FROM artifacts WHERE dedup_primary = 1"
    )


def build_records(rows, require_verified=True):
    records, dropped = [], Counter()
    sha_status = Counter()
    seen_hashes = set()
    n_rows = 0

    for row in rows:
        n_rows += 1

        if row["content_fetched"] == 0:
            dropped["content_not_fetched"] += 1
            continue
        sha_status[row["content_sha_ok"]] += 1
        if require_verified and row["content_sha_ok"] not in VERIFIED_SHA_VALUES:
            dropped["content_sha_unverified"] += 1
            continue

        raw = row["content"]
        problem = content_problem(raw)
        if problem:
            dropped[problem] += 1
            continue

        content = normalise_content(raw)
        if len(content) < MIN_CONTENT_CHARS:
            dropped["content_too_short"] += 1
            continue

        content_hash = sha256(content)
        if content_hash in seen_hashes:
            dropped["duplicate_after_normalisation"] += 1
            continue
        seen_hashes.add(content_hash)

        fm, fm_valid = parse_frontmatter(content)

        # --- name: DB column -> frontmatter -> directory name -> heading ---
        name, name_source = clean_text(row["name"]), "db"
        if not name:
            name, name_source = clean_text(fm.get("name")), "frontmatter"
        if not name:
            name, name_source = clean_text(name_from_path(row["path"])), "path"
        if not name:
            name, name_source = clean_text(first_heading(content)), "heading"
        if not name:
            name, name_source = None, "missing"

        # --- description: DB column -> frontmatter ---
        description, desc_source = clean_text(row["description"]), "db"
        if not description:
            description, desc_source = clean_text(fm.get("description")), "frontmatter"
        if not description:
            description, desc_source = None, "missing"

        records.append({
            "skill_id": content_hash[:12],
            "content_hash": content_hash,
            "name": name,
            "name_source": name_source,
            "description": description,
            "description_source": desc_source,
            "content": content,
            "content_chars": len(content),
            "frontmatter_valid": int(bool(fm_valid)),
            "repo_full_name": row["repo_full_name"],
            "path": row["path"],
            "location_class": row["location_class"],
            "file_sha": row["file_sha"],
            "content_sha_ok": row["content_sha_ok"],
            "sibling_count": row["sibling_count"],
            "has_scripts": row["has_scripts"],
            "has_references": row["has_references"],
        })

    return records, dropped, n_rows, sha_status


def sample_records(records, size, seed):
    """Reproducible sample, independent of DB row order."""
    ordered = sorted(records, key=lambda r: r["content_hash"])
    if size >= len(ordered):
        return ordered
    rng = random.Random(seed)
    return rng.sample(ordered, size)


# --------------------------------------------------------------------------- #
# Export
# --------------------------------------------------------------------------- #
def write_csv(records, path):
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=OUTPUT_FIELDS, quoting=csv.QUOTE_ALL, extrasaction="ignore"
        )
        writer.writeheader()
        writer.writerows(records)


def write_jsonl(records, path):
    with open(path, "w", encoding="utf-8") as f:
        for rec in records:
            row = {k: rec[k] for k in OUTPUT_FIELDS}
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--db", type=Path, default=DEFAULT_DB)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--sample", action=argparse.BooleanOptionalAction, default=True,
                        help="Draw a seeded sample (default). Use --no-sample to write "
                             "all valid unique skills instead.")
    parser.add_argument("--sample-size", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--format", choices=["csv", "jsonl", "both"], default="csv")
    parser.add_argument("--allow-unverified", action="store_true",
                        help="Keep rows whose content_sha_ok is not 1 or 2 "
                             "(default: drop them)")
    args = parser.parse_args()

    if not args.db.exists():
        raise SystemExit(f"Database not found: {args.db}")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    conn = sqlite3.connect(args.db)
    try:
        records, dropped, n_rows, sha_status = build_records(
            load_rows(conn), require_verified=not args.allow_unverified
        )
    finally:
        conn.close()

    if args.sample:
        output_records = sample_records(records, args.sample_size, args.seed)
        stem = f"skills_sample_{len(output_records)}_seed{args.seed}"
    else:
        output_records = sorted(records, key=lambda r: r["content_hash"])
        stem = f"skills_all_{len(output_records)}"
    outputs = []
    if args.format in ("csv", "both"):
        p = args.out_dir / f"{stem}.csv"
        write_csv(output_records, p)
        outputs.append(p)
    if args.format in ("jsonl", "both"):
        p = args.out_dir / f"{stem}.jsonl"
        write_jsonl(output_records, p)
        outputs.append(p)

    report = {
        "database": relative_path(args.db),
        "sampled": args.sample,
        "seed": args.seed if args.sample else None,
        "dedup_primary_rows": n_rows,
        "content_sha_ok_distribution": {str(k): v for k, v in sha_status.items()},
        "dropped": dict(dropped),
        "valid_unique_skills": len(records),
        "records_written": len(output_records),
        "name_sources": dict(Counter(r["name_source"] for r in output_records)),
        "description_sources": dict(Counter(r["description_source"] for r in output_records)),
        "valid_frontmatter": sum(r["frontmatter_valid"] for r in output_records),
    }
    report_path = args.out_dir / f"{stem}_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"Unique rows (dedup_primary=1): {n_rows}")
    print(f"content_sha_ok distribution: {dict(sha_status)}")
    print(f"Dropped: {dict(dropped) or 'none'}")
    print(f"Valid unique skills: {len(records)}")
    if args.sample:
        print(f"Sampled: {len(output_records)} (seed={args.seed})")
    else:
        print(f"Wrote all records: {len(output_records)}")
    for p in outputs + [report_path]:
        print("Wrote:", p)


if __name__ == "__main__":
    main()
