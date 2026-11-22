"""Tests for the keyword-based baseline classifier (src/keyword_classifier.py)."""

import json
import sys
from pathlib import Path

import pandas as pd
import pytest
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import keyword_classifier as kc  # noqa: E402


# --------------------------------------------------------------------------
# Helpers / fixtures
# --------------------------------------------------------------------------

@pytest.fixture
def patterns():
    """Small, controlled dictionaries so tests don't depend on keywords.yaml."""
    return kc.compile_patterns(
        {
            "testing": ["pytest", "unit test", "ci/cd"],
            "debugging": ["debug", "stack trace"],
            "deployment": ["docker", "ci/cd", "next.js"],
            "other": [],
        }
    )


def classify(patterns, name="", description="", content="", min_matches=1):
    return kc.classify_skill(name, description, content, patterns, min_matches)


# --------------------------------------------------------------------------
# compile_patterns: boundary and case handling
# --------------------------------------------------------------------------

class TestCompilePatterns:
    def test_matches_whole_word_only(self, patterns):
        cats, _ = classify(patterns, content="Run the latest contest builds")
        assert cats == ["other"]

    def test_does_not_match_inside_longer_word(self):
        pats = kc.compile_patterns({"debugging": ["bug"]})
        cats, _ = classify(pats, content="debugging is fun")
        assert cats == ["other"]

    def test_plural_needs_its_own_entry(self):
        pats = kc.compile_patterns({"testing": ["test"]})
        assert classify(pats, content="write tests")[0] == ["other"]
        pats = kc.compile_patterns({"testing": ["test", "tests"]})
        assert classify(pats, content="write tests")[0] == ["testing"]

    def test_case_insensitive_text(self, patterns):
        cats, matched = classify(patterns, content="Use PyTest and DOCKER")
        assert set(cats) == {"testing", "deployment"}
        assert matched["testing"] == ["pytest"]

    def test_case_insensitive_keyword(self):
        pats = kc.compile_patterns({"deployment": ["Docker"]})
        assert classify(pats, content="docker compose")[0] == ["deployment"]

    @pytest.mark.parametrize("text", ["set up ci/cd today", "(ci/cd)", "CI/CD."])
    def test_keyword_with_slash(self, patterns, text):
        cats, _ = classify(patterns, content=text)
        assert "deployment" in cats

    def test_keyword_with_dot_is_literal(self, patterns):
        assert "deployment" in classify(patterns, content="a next.js app")[0]
        # "." must not act as a regex wildcard
        assert classify(patterns, content="a nextxjs app")[0] == ["other"]

    def test_phrase_matches_with_single_space(self, patterns):
        assert "testing" in classify(patterns, content="write a unit test")[0]

    def test_punctuation_adjacent_matches(self, patterns):
        assert "debugging" in classify(patterns, content="debug, then fix.")[0]

    def test_duplicate_keywords_are_deduplicated(self):
        pats = kc.compile_patterns({"testing": ["pytest", "pytest"]})
        assert len(pats["testing"]) == 1


# --------------------------------------------------------------------------
# strip_frontmatter
# --------------------------------------------------------------------------

class TestStripFrontmatter:
    def test_removes_frontmatter(self):
        content = "---\nname: x\ndescription: pytest\n---\n# Body\ntext"
        assert kc.strip_frontmatter(content) == "# Body\ntext"

    def test_no_frontmatter_unchanged(self):
        content = "# Title\nsome text"
        assert kc.strip_frontmatter(content) == content

    def test_horizontal_rule_later_in_doc_not_stripped(self):
        content = "# Title\n\n---\n\nmore text\n---\n"
        assert kc.strip_frontmatter(content) == content

    def test_only_first_block_removed(self):
        content = "---\na: 1\n---\nbody\n---\nb: 2\n---\nend"
        assert kc.strip_frontmatter(content) == "body\n---\nb: 2\n---\nend"

    def test_keyword_only_in_frontmatter_not_matched_from_content(self, patterns):
        content = "---\ndescription: pytest\n---\n# Body"
        cats, _ = classify(patterns, content=content)
        assert cats == ["other"]


# --------------------------------------------------------------------------
# classify_skill: which fields are searched
# --------------------------------------------------------------------------

class TestFieldsSearched:
    def test_matches_name(self, patterns):
        cats, _ = classify(patterns, name="docker-helper")
        assert cats == ["deployment"]

    def test_matches_description(self, patterns):
        cats, _ = classify(patterns, description="Helps you debug crashes")
        assert cats == ["debugging"]

    def test_matches_content(self, patterns):
        cats, _ = classify(patterns, content="# Guide\nRun pytest first.")
        assert cats == ["testing"]

    def test_combines_fields_for_one_category(self, patterns):
        cats, matched = classify(
            patterns,
            description="Read the stack trace",
            content="Then debug it",
            min_matches=2,
        )
        assert cats == ["debugging"]
        assert set(matched["debugging"]) == {"debug", "stack trace"}


# --------------------------------------------------------------------------
# classify_skill: multi-label, fallback, thresholds
# --------------------------------------------------------------------------

class TestAssignment:
    def test_multiple_categories(self, patterns):
        cats, matched = classify(patterns, content="Run pytest and docker, then debug")
        assert set(cats) == {"testing", "debugging", "deployment"}
        assert set(matched) == set(cats)

    def test_shared_keyword_counts_for_every_category(self, patterns):
        # "ci/cd" is listed under both testing and deployment
        cats, matched = classify(patterns, content="our ci/cd setup")
        assert set(cats) == {"testing", "deployment"}
        assert matched["testing"] == ["ci/cd"]
        assert matched["deployment"] == ["ci/cd"]

    def test_no_match_falls_back_to_other(self, patterns):
        cats, matched = classify(patterns, content="nothing relevant here")
        assert cats == ["other"]
        assert matched == {}

    def test_empty_skill_is_other(self, patterns):
        assert classify(patterns) == (["other"], {})

    def test_other_never_combined_with_other_categories(self, patterns):
        cats, _ = classify(patterns, content="pytest")
        assert "other" not in cats

    def test_keywords_listed_under_other_are_ignored(self):
        pats = kc.compile_patterns({"testing": ["pytest"], "other": ["misc"]})
        cats, matched = classify(pats, content="misc stuff")
        assert cats == ["other"]
        assert matched == {}

    def test_at_least_one_category_always_assigned(self, patterns):
        for text in ["", "zzz", "pytest", "docker pytest debug"]:
            cats, _ = classify(patterns, content=text)
            assert len(cats) >= 1

    def test_matched_keywords_are_distinct_and_in_dictionary_order(self, patterns):
        _, matched = classify(patterns, content="stack trace then debug, debug again")
        assert matched["debugging"] == ["debug", "stack trace"]

    def test_categories_follow_dictionary_order(self, patterns):
        cats, _ = classify(patterns, content="docker pytest debug")
        assert cats == ["testing", "debugging", "deployment"]


class TestMinMatches:
    def test_below_threshold_not_assigned(self, patterns):
        cats, _ = classify(patterns, content="pytest only", min_matches=2)
        assert cats == ["other"]

    def test_at_threshold_assigned(self, patterns):
        cats, matched = classify(patterns, content="pytest and unit test", min_matches=2)
        assert cats == ["testing"]
        assert set(matched["testing"]) == {"pytest", "unit test"}

    def test_repeated_keyword_counts_once(self, patterns):
        cats, _ = classify(patterns, content="pytest pytest pytest", min_matches=2)
        assert cats == ["other"]

    def test_threshold_applies_per_category(self, patterns):
        cats, _ = classify(
            patterns, content="pytest, unit test, and docker", min_matches=2
        )
        assert cats == ["testing"]


# --------------------------------------------------------------------------
# Missing / odd input values
# --------------------------------------------------------------------------

class TestMissingValues:
    def test_none_fields(self, patterns):
        assert classify(patterns, name=None, description=None, content=None) == (
            ["other"],
            {},
        )

    def test_nan_fields(self, patterns):
        nan = float("nan")
        cats, _ = kc.classify_skill(nan, nan, "run pytest", patterns)
        assert cats == ["testing"]

    def test_non_string_name_is_coerced(self, patterns):
        assert classify(patterns, name=123)[0] == ["other"]


# --------------------------------------------------------------------------
# classify_dataframe
# --------------------------------------------------------------------------

class TestClassifyDataframe:
    def test_record_structure(self, patterns):
        df = pd.DataFrame(
            [
                {
                    "name": "runner",
                    "description": "runs pytest",
                    "content": "use docker",
                    "content_hash": "abc123",
                }
            ]
        )
        (rec,) = kc.classify_dataframe(df, patterns)
        assert set(rec) == {"name", "content_hash", "categories", "matched_keywords"}
        assert rec["name"] == "runner"
        assert rec["content_hash"] == "abc123"
        assert set(rec["categories"]) == {"testing", "deployment"}
        assert rec["matched_keywords"]["testing"] == ["pytest"]

    def test_one_record_per_row_in_order(self, patterns):
        df = pd.DataFrame(
            {
                "name": ["a", "b", "c"],
                "description": ["", "", ""],
                "content": ["pytest", "nothing", "docker"],
                "content_hash": ["1", "2", "3"],
            }
        )
        records = kc.classify_dataframe(df, patterns)
        assert [r["name"] for r in records] == ["a", "b", "c"]
        assert [r["categories"] for r in records] == [
            ["testing"],
            ["other"],
            ["deployment"],
        ]

    def test_missing_content_hash_column(self, patterns):
        df = pd.DataFrame({"name": ["a"], "description": ["x"], "content": ["pytest"]})
        (rec,) = kc.classify_dataframe(df, patterns)
        assert rec["content_hash"] == ""

    def test_nan_cells_handled(self, patterns):
        df = pd.DataFrame(
            {
                "name": ["a"],
                "description": [float("nan")],
                "content": [None],
                "content_hash": ["h"],
            }
        )
        (rec,) = kc.classify_dataframe(df, patterns)
        assert rec["categories"] == ["other"]

    def test_min_matches_is_forwarded(self, patterns):
        df = pd.DataFrame(
            {"name": ["a"], "description": [""], "content": ["pytest"], "content_hash": ["h"]}
        )
        (rec,) = kc.classify_dataframe(df, patterns, min_matches=2)
        assert rec["categories"] == ["other"]

    def test_empty_dataframe(self, patterns):
        df = pd.DataFrame(columns=["name", "description", "content", "content_hash"])
        assert kc.classify_dataframe(df, patterns) == []


# --------------------------------------------------------------------------
# save_jsonl
# --------------------------------------------------------------------------

class TestSaveJsonl:
    def test_round_trip(self, tmp_path):
        records = [
            {"name": "a", "categories": ["testing"], "matched_keywords": {"testing": ["pytest"]}},
            {"name": "b", "categories": ["other"], "matched_keywords": {}},
        ]
        out = tmp_path / "out.jsonl"
        kc.save_jsonl(records, out)
        lines = out.read_text(encoding="utf-8").splitlines()
        assert [json.loads(line) for line in lines] == records

    def test_creates_parent_directories(self, tmp_path):
        out = tmp_path / "nested" / "dir" / "out.jsonl"
        kc.save_jsonl([{"name": "a"}], out)
        assert out.exists()

    def test_non_ascii_preserved(self, tmp_path):
        out = tmp_path / "out.jsonl"
        kc.save_jsonl([{"name": "技能"}], out)
        assert "技能" in out.read_text(encoding="utf-8")

    def test_empty_records_writes_empty_file(self, tmp_path):
        out = tmp_path / "out.jsonl"
        kc.save_jsonl([], out)
        assert out.read_text(encoding="utf-8") == ""

    def test_overwrites_existing_file(self, tmp_path):
        out = tmp_path / "out.jsonl"
        kc.save_jsonl([{"name": "old"}, {"name": "older"}], out)
        kc.save_jsonl([{"name": "new"}], out)
        assert len(out.read_text(encoding="utf-8").splitlines()) == 1


# --------------------------------------------------------------------------
# load_keywords
# --------------------------------------------------------------------------

def _write_yaml(path, data):
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    return path


class TestLoadKeywords:
    def test_loads_matching_files(self, tmp_path):
        kw = _write_yaml(
            tmp_path / "kw.yaml", {"keywords": {"testing": ["pytest"], "other": []}}
        )
        cat = _write_yaml(
            tmp_path / "cat.yaml", {"categories": [{"id": "testing"}, {"id": "other"}]}
        )
        assert kc.load_keywords(kw, cat) == {"testing": ["pytest"], "other": []}

    def test_null_list_becomes_empty(self, tmp_path):
        kw = _write_yaml(tmp_path / "kw.yaml", {"keywords": {"testing": None}})
        cat = _write_yaml(tmp_path / "cat.yaml", {"categories": [{"id": "testing"}]})
        assert kc.load_keywords(kw, cat) == {"testing": []}

    def test_unknown_category_raises(self, tmp_path):
        kw = _write_yaml(
            tmp_path / "kw.yaml", {"keywords": {"testing": [], "bogus": []}}
        )
        cat = _write_yaml(tmp_path / "cat.yaml", {"categories": [{"id": "testing"}]})
        with pytest.raises(ValueError, match="bogus"):
            kc.load_keywords(kw, cat)

    def test_missing_category_raises(self, tmp_path):
        kw = _write_yaml(tmp_path / "kw.yaml", {"keywords": {"testing": []}})
        cat = _write_yaml(
            tmp_path / "cat.yaml", {"categories": [{"id": "testing"}, {"id": "security"}]}
        )
        with pytest.raises(ValueError, match="security"):
            kc.load_keywords(kw, cat)


class TestRealConfig:
    """Sanity checks on the shipped config/keywords.yaml."""

    def test_real_keywords_match_real_categories(self):
        keywords = kc.load_keywords()
        assert kc.FALLBACK_CATEGORY in keywords
        assert keywords[kc.FALLBACK_CATEGORY] == []

    def test_every_non_fallback_category_has_keywords(self):
        keywords = kc.load_keywords()
        for cat, kws in keywords.items():
            if cat != kc.FALLBACK_CATEGORY:
                assert kws, f"{cat} has no keywords"

    def test_keywords_are_nonempty_strings(self):
        for cat, kws in kc.load_keywords().items():
            for kw in kws:
                assert isinstance(kw, str) and kw.strip(), f"bad keyword in {cat}: {kw!r}"

    def test_real_patterns_compile_and_classify(self):
        pats = kc.compile_patterns(kc.load_keywords())
        cats, _ = kc.classify_skill(
            "pytest-helper",
            "Write unit tests with pytest and improve test coverage",
            "",
            pats,
            min_matches=2,
        )
        assert "testing" in cats
