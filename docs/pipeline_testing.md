# Pipeline testing — issue #11

Run these commands from the project root:

```powershell
.\.venv\Scripts\python.exe -m pytest -q tests/test_skill_extraction.py tests/test_pipeline_integration.py
.\.venv\Scripts\python.exe -m pytest -q
```

The tests use temporary files and invented examples. They do not read the raw
project database, change saved labels or predictions, or require Ollama.

## Preprocessing and sampling

`tests/test_skill_extraction.py` checks missing metadata, line-ending and hash
normalization, unusable content, frontmatter parsing and fallback behavior,
duplicate removal, source verification status, and long Unicode content.

The sampling test verifies that seed 42 selects the same five distinct records
when the input order is reversed, without modifying the source list. It also
checks that requesting more records than available returns every record in a
stable order.

## Complete workflow

`tests/test_pipeline_integration.py` creates a small SQLite database and runs:

1. Extraction and CSV/JSONL export.
2. Keyword classification with a small test keyword dictionary.
3. AI classification with preset responses replacing every Ollama request.
4. Evaluation against explicitly defined fixture labels.
5. Category distribution reports, including CSVs and PNGs.
6. Error analysis and per-skill error exports.

The fixture includes a normalized duplicate, an empty record, and a record
excluded by `dedup_primary`. The fake model first returns malformed JSON for
one skill, allowing the integration test to verify the retry and parsing path.

The keyword fixture deliberately produces one extra `testing` assignment.
Expected keyword micro-F1 is 10/11, exact-match accuracy is 3/4, and the error
report must contain one false positive and no false negatives. The AI fixture
has perfect preset answers. These are software test expectations, not research
results or evidence of real model quality.

## Existing coverage

- `test_keyword_classifier.py`: known examples, matching rules, missing values,
  configuration validation, and JSONL exports.
- `test_ai_classifier.py`: structured response validation, retries, API failures,
  output limits, and bounded long Unicode input.
- `test_evaluate_classifiers.py`: known metric values, hash-based matching,
  malformed inputs, split validation, incomplete coverage, and report exports.
- `test_category_distribution.py`: frequency and pair counts, percentages,
  incomplete input policies, and report generation.
- `test_error_analysis.py`: Jaccard comparisons, FP/FN totals, failed predictions,
  and report generation.
- `test_manual_labeling.py`: label validation, assignments, resuming, frozen
  guidelines, and separate practice/evaluation exports.

## What a passing run establishes

Passing these tests checks the file contracts and calculations connecting the
pipeline stages. It does not prove that model answers are correct or identical
across hardware and Ollama versions. Record the full-suite result in the PR
after running it on your machine. No new dependency is required.
