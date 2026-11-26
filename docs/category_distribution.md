# Skill category distribution — issue #9

This task describes which categories a classifier assigns most often in the
processed GitSkills sample. It counts category assignments, calculates the
percentage of skills in each category, identifies overlapping category pairs,
generates charts, and writes a summary of the measured patterns.

These are **predicted category distributions**, not accuracy scores or human
reference labels. This task can run before manual labeling in issue #7 finishes.
The script reads saved predictions and never calls Ollama or modifies labels.

## Setup and demonstration

Use the existing environment and dependencies; no requirements changes are needed.
Run commands from the project root:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe src/category_distribution.py --demo --out results/category_distribution_demo
```

The demonstration uses six invented skills and five category IDs. Expected
counts are testing 3, documentation 3, development 2, other 1, and security 0.
Testing and documentation appear together in two skills. Three of the six skills
have multiple labels. All demo outputs are marked synthetic and must not be
presented as project findings.

## Run on the existing keyword predictions

```powershell
.\.venv\Scripts\python.exe src/category_distribution.py `
    --predictions results/keyword_classification.jsonl `
    --name keyword `
    --out results/category_distribution_keyword
```

By default the source cohort is the complete
`data/processed/skills_sample_500_seed42.csv`. Its content hashes are verified
against normalized skill content using the existing source loader. The existing
keyword file can be used directly if it covers that cohort. If predictions do
not exist, generate them first with `src/keyword_classifier.py`.

Use a new output directory for each run; an existing directory is preserved.

## Options and incomplete predictions

- `--source PATH`: a skills CSV with `name`, `description`, `content`, and
  `content_hash`; defaults to the 500-skill processed sample.
- `--predictions PATH`: predictions JSONL; defaults to the keyword output.
- `--categories PATH`: taxonomy YAML; defaults to `config/categories.yaml`.
- `--name TEXT`: a display label; defaults to the prediction file's stem.
- `--out PATH`: a new report folder; defaults to `results/category_distribution`.
- `--demo`: use only invented examples and no project inputs.
- `--allow-incomplete`: explicitly permit a partial report using only successful
  predictions, with coverage warnings and the actual denominator recorded.

The default command requires a successful prediction for every selected source
skill. Missing or failed predictions stop the run before any reports are written.
They are never assigned the `other` category. Zero successful matches are rejected
even with `--allow-incomplete`. Prediction rows outside the source cohort are
ignored and counted. Skills are matched by hash, never name or input order.

For a deliberately partial AI report:

```powershell
.\.venv\Scripts\python.exe src/category_distribution.py `
    --predictions results/ai_classification.jsonl `
    --name ai_partial `
    --allow-incomplete `
    --out results/category_distribution_ai_partial
```

The existing interrupted AI run does not cover the full 500-skill sample. A
partial report is useful for checking outputs, but its distribution may be biased
toward the successfully processed skills. Do not compare it directly with the
500-skill baseline distribution or call it the complete sample's distribution.

For a fair AI-versus-keyword distribution comparison, use complete predictions
for the same source CSV. Both commands must report the same source and successful
skill counts, with matching cohort digests in `report.json`. If you later use the
270 evaluation-input CSV from the evaluation guide, pass that CSV as `--source`
to **both** distribution runs. Do not mix that cohort with the 500-skill sample.

## Generated files

- `category_frequencies.csv`: category ID, number of skills, and percentage.
- `cooccurrence.csv`: every unordered category pair, count, and percentage.
- `labels_per_skill.csv`: how many skills received one, two, or more labels.
- `category_frequencies.png`: a horizontal frequency bar chart with counts and percentages.
- `cooccurrence.png`: a symmetric heatmap of category-pair counts; the diagonal is omitted.
- `summary.md`: coverage, frequency table, frequent categories, recurring pairs,
  multiple-label statistics, and interpretation notes.
- `report.json`: all counts and summaries, coverage and unavailable IDs, input
  checksums, cohort digests, model/run identifiers when available, implementation
  checksum, and dependency versions.

PNG charts can be included in the research report. Charts are generated without
opening a plotting window, using [Matplotlib](https://matplotlib.org/stable/api/_as_gen/matplotlib.axes.Axes.barh.html).
CSV percentages retain their precision; tables and chart labels are rounded for display.

## Counting rules and interpretation

1. Each unique skill contributes at most once to a category. Duplicate skill IDs,
   duplicate category IDs, unknown IDs, mixed model/run identifiers, and `other`
   combined with another category are rejected by the shared prediction loader.
2. Category percentage = category skill count / successfully classified source
   skills × 100. It is not a percentage of all label assignments. Percentages can
   sum above 100% because one skill can receive several labels.
3. Each unordered category pair is counted once per skill. A three-label skill
   contributes to three different pairs. Pair percentages use the same successful
   skill denominator. All taxonomy categories and pairs remain in CSVs, including
   zero counts.
4. The summary lists recurring pairs occurring in at least two skills, up to ten
   pairs in descending frequency. Full counts are retained in CSV/JSON. It reports
   ties for the most frequent category instead of selecting a single winner.
5. A frequent pair shows overlap in assignments; frequency alone does not prove
   an association independent of how common the individual categories are.
6. Counts describe this selected sample and classifier. They do not establish
   the true distribution across the entire GitSkills database or show which
   classifier is more accurate. Human-reference evaluation is handled by issue #8.

Review the generated observations before using them in the paper. Keep classifier
configuration and metadata alongside final experiment outputs to document how
the predictions were generated.

## What to commit

Commit `src/category_distribution.py`, `tests/test_category_distribution.py`,
this guide, and the README update. Trial/demo reports do not need to be pushed.
Choose which final charts and reports to archive with the team. No `.gitignore`
or requirements changes are needed for this implementation.
