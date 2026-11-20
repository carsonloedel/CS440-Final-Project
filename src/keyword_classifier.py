"""Keyword-based baseline classifier for agent skills.

Matches the keyword dictionaries in config/keywords.yaml against a skill's
name, description, and content, and assigns every category with enough
distinct keyword hits (multi-label). Skills with no hits get "other".

Usage:
    python src/keyword_classifier.py
    python src/keyword_classifier.py --input data/processed/skills_sample_500_seed42.csv \
        --output results/keyword_classification.jsonl --min-matches 2

Output is JSON Lines, one object per skill:
    {"name": ..., "content_hash": ..., "categories": [...],
     "matched_keywords": {"<category>": ["kw", ...], ...}}
"""

import argparse
import json
import re
from pathlib import Path

import pandas as pd
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_KEYWORDS = PROJECT_ROOT / "config" / "keywords.yaml"
DEFAULT_CATEGORIES = PROJECT_ROOT / "config" / "categories.yaml"
DEFAULT_INPUT = PROJECT_ROOT / "data" / "processed" / "skills_sample_500_seed42.csv"
DEFAULT_OUTPUT = PROJECT_ROOT / "results" / "keyword_classification.jsonl"

FALLBACK_CATEGORY = "other"
_FRONTMATTER = re.compile(r"\A\s*---\s*\n.*?\n---\s*\n", re.DOTALL)


def load_keywords(keywords_path=DEFAULT_KEYWORDS, categories_path=DEFAULT_CATEGORIES):
    """Load {category: [keywords]} and check it matches categories.yaml."""
    with open(keywords_path, encoding="utf-8") as f:
        keywords = yaml.safe_load(f)["keywords"]
    with open(categories_path, encoding="utf-8") as f:
        category_ids = {c["id"] for c in yaml.safe_load(f)["categories"]}

    unknown = set(keywords) - category_ids
    missing = category_ids - set(keywords)
    if unknown or missing:
        raise ValueError(
            f"keywords.yaml and categories.yaml disagree: "
            f"unknown={sorted(unknown)}, missing={sorted(missing)}"
        )
    return {cat: list(kws or []) for cat, kws in keywords.items()}


def compile_patterns(keywords):
    """Compile one case-insensitive, boundary-aware regex per keyword.

    Lookarounds (not \\b) are used so keywords with punctuation such as
    "ci/cd" or "next.js" still match on whole-token boundaries.
    """
    return {
        cat: [
            (kw, re.compile(rf"(?<![a-z0-9]){re.escape(kw.lower())}(?![a-z0-9])"))
            for kw in dict.fromkeys(kws)  # dedupe, keep order
        ]
        for cat, kws in keywords.items()
    }


def strip_frontmatter(content):
    """Drop the YAML frontmatter block (its description is matched separately)."""
    return _FRONTMATTER.sub("", content, count=1)


def _clean(value):
    return "" if value is None or (isinstance(value, float) and pd.isna(value)) else str(value)


def classify_skill(name, description, content, patterns, min_matches=1):
    """Return (categories, matched_keywords) for a single skill."""
    text = "\n".join(
        [_clean(name), _clean(description), strip_frontmatter(_clean(content))]
    ).lower()

    matched = {}
    for cat, cat_patterns in patterns.items():
        if cat == FALLBACK_CATEGORY:
            continue
        hits = [kw for kw, pat in cat_patterns if pat.search(text)]
        if len(hits) >= min_matches:
            matched[cat] = hits

    categories = list(matched) or [FALLBACK_CATEGORY]
    return categories, matched


def classify_dataframe(df, patterns, min_matches=1):
    """Classify every row; returns a list of JSON-serialisable records."""
    records = []
    for row in df.itertuples(index=False):
        categories, matched = classify_skill(
            row.name, row.description, row.content, patterns, min_matches
        )
        records.append(
            {
                "name": _clean(row.name),
                "content_hash": _clean(getattr(row, "content_hash", "")),
                "categories": categories,
                "matched_keywords": matched,
            }
        )
    return records


def save_jsonl(records, output_path):
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT, help="skills CSV")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="output .jsonl")
    parser.add_argument("--keywords", type=Path, default=DEFAULT_KEYWORDS)
    parser.add_argument(
        "--min-matches",
        type=int,
        default=2,
        help="distinct keywords required to assign a category (default: 2)",
    )
    args = parser.parse_args()

    patterns = compile_patterns(load_keywords(args.keywords))
    df = pd.read_csv(args.input)
    records = classify_dataframe(df, patterns, args.min_matches)
    save_jsonl(records, args.output)

    counts = {}
    for rec in records:
        for cat in rec["categories"]:
            counts[cat] = counts.get(cat, 0) + 1
    print(f"Classified {len(records)} skills -> {args.output}")
    for cat, n in sorted(counts.items(), key=lambda kv: -kv[1]):
        print(f"  {cat:15s} {n}")
    print(f"Mean labels per skill: {sum(len(r['categories']) for r in records) / len(records):.2f}")


if __name__ == "__main__":
    main()
