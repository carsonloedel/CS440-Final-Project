"""Preprocessing and sampling checks using invented skill records."""

import hashlib
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import skill_extraction as extraction


BODY = "# Example\n\nThis invented skill contains enough text for preprocessing."
FRONTMATTER = (
    "---\nname: example\ndescription: >\n"
    "  A folded description\n  spanning two lines.\n---\n\n" + BODY
)


def source_row(content=BODY, **changes):
    row = {
        "content": content, "content_fetched": 1, "content_sha_ok": 1,
        "name": None, "description": None, "path": "skills/example/SKILL.md",
        "repo_full_name": "fixture/project", "location_class": None,
        "file_sha": None, "sibling_count": 0,
        "has_scripts": 0, "has_references": 0,
    }
    row.update(changes)
    return row


@pytest.mark.parametrize("value, expected", [
    (None, None), ("", None), (" \t\n", None),
    ("  example  ", "example"), (b" example ", "example"),
])
def test_missing_and_padded_metadata(value, expected):
    assert extraction.clean_text(value) == expected


def test_normalized_content_has_the_same_hash_across_line_endings():
    expected = "# Example\n\nText with accented characters: caf\u00e9."
    variants = [expected, expected.replace("\n", "\r\n"),
                "\ufeff" + expected.replace("\n", "\r") + "\x00\n"]
    expected_hash = hashlib.sha256(expected.encode("utf-8")).hexdigest()
    for content in variants:
        normalized = extraction.normalise_content(content)
        assert normalized == expected
        assert extraction.sha256(normalized) == expected_hash


@pytest.mark.parametrize("content, reason", [
    (None, "content_null"), (123, "content_not_text"),
    (" \n\t", "content_empty"), ("short", "content_too_short"),
    (BODY + "\x00", "content_has_nul_bytes"),
    ("\ufffd" * 100, "content_garbled"),
])
def test_unusable_content_is_rejected_with_a_reason(content, reason):
    assert extraction.content_problem(content) == reason
    records, dropped, count, _ = extraction.build_records([source_row(content)])
    assert records == []
    assert dict(dropped) == {reason: 1}
    assert count == 1


def test_frontmatter_supports_quoted_names_and_folded_descriptions():
    text = FRONTMATTER.replace("name: example", 'name: "example"')
    metadata, valid = extraction.parse_frontmatter(text)
    assert valid is True
    assert metadata == {
        "name": "example",
        "description": "A folded description spanning two lines.",
    }


@pytest.mark.parametrize("text", [
    BODY,
    "---\nname: unfinished\n" + BODY,
    "---\nunknown: value\n---\n" + BODY,
])
def test_missing_or_unclosed_frontmatter_does_not_invent_metadata(text):
    assert extraction.parse_frontmatter(text) == ({}, False)


def test_duplicates_are_removed_after_normalization():
    rows = [source_row("\ufeff" + FRONTMATTER.replace("\n", "\r\n")),
            source_row(FRONTMATTER + "\n\n")]
    records, dropped, count, _ = extraction.build_records(rows)
    assert count == 2
    assert len(records) == 1
    assert records[0]["content"] == FRONTMATTER
    assert dict(dropped) == {"duplicate_after_normalisation": 1}


def test_fetch_and_hash_verification_filter_unusable_source_rows():
    rows = [source_row(content_fetched=0), source_row(content_sha_ok=None),
            source_row(content_sha_ok=2)]
    records, dropped, count, _ = extraction.build_records(rows)
    assert count == 3
    assert len(records) == 1
    assert records[0]["content_sha_ok"] == 2
    assert dict(dropped) == {
        "content_not_fetched": 1, "content_sha_unverified": 1,
    }


@pytest.mark.parametrize("content, changes, name, origin, description", [
    (FRONTMATTER, {"name": "Database name", "description": "Database text"},
     "Database name", "db", "Database text"),
    (FRONTMATTER, {"name": " "}, "example", "frontmatter",
     "A folded description spanning two lines."),
    (BODY, {"path": "skills/fallback/SKILL.md"}, "fallback", "path", None),
    (BODY, {"path": None}, "Example", "heading", None),
])
def test_metadata_fallbacks(content, changes, name, origin, description):
    records, dropped, _, _ = extraction.build_records([source_row(content, **changes)])
    assert not dropped
    assert records[0]["name"] == name
    assert records[0]["name_source"] == origin
    assert records[0]["description"] == description


def test_long_unicode_content_is_preserved_by_preprocessing():
    content = "# Long example\n\n" + "caf\u00e9 \u6f22\u5b57 \U0001f600\n" * 20000
    records, dropped, _, _ = extraction.build_records([source_row(content)])
    assert not dropped
    assert records[0]["content"] == content.strip()
    assert records[0]["content_hash"] == extraction.sha256(content.strip())


def test_fixed_seed_sampling_is_independent_of_source_order():
    records = [{"content_hash": f"{index:064x}"} for index in range(20)]
    original = list(records)
    first = extraction.sample_records(records, 5, 42)
    second = extraction.sample_records(list(reversed(records)), 5, 42)
    assert first == second
    assert len({row["content_hash"] for row in first}) == 5
    assert records == original
    assert extraction.sample_records(list(reversed(records)), 100, 42) == records
