# Error analysis

`src/error_analysis.py` examines where the AI classifier and the keyword
baseline go wrong, compared with the held-out human labels. It supports the
research question "What types of classification errors occur most frequently?"

Like `src/evaluate_classifiers.py`, it only reads existing files. It does not
call Ollama and does not change any labels or predictions.

## What can run now

The real analysis needs the finished human labels. Until then, try the script on
four invented examples (no project data, no model calls):

```powershell
.\.venv\Scripts\python.exe src/error_analysis.py --demo --out results/error_analysis_demo
.\.venv\Scripts\python.exe -m pytest -q tests/test_error_analysis.py
```

Demo output is marked `synthetic_demo` and is not a project result. Each run
needs a new `--out` folder; an existing folder is never overwritten.

## Real analysis - after issue #7 is complete

Prerequisites are the same as for the [evaluation guide](evaluation.md):

- `data/labels/team/evaluation_labels.jsonl`, exported by
  `src/manual_labeling.py export` (the 270 evaluation labels).
- A keyword predictions file, for example `results/keyword_classification.jsonl`.
- An AI predictions file, for example `results/ai_classification.jsonl`.

```powershell
.\.venv\Scripts\python.exe src/error_analysis.py `
    --ai results/ai_classification.jsonl `
    --keyword results/keyword_classification.jsonl `
    --out results/error_analysis
```

| Option | Default |
|---|---|
| `--labels` | `data/labels/team/evaluation_labels.jsonl` |
| `--selection` | `data/labels/team/selection.json` |
| `--categories` | `config/categories.yaml` |
| `--ai` | `results/ai_classification.jsonl` |
| `--keyword` | `results/keyword_classification.jsonl` |
| `--out` | `results/error_analysis` |
| `--demo` | off |

Inputs are validated with the same rules as the evaluator: labels must match
the evaluation selection, practice skills are rejected, and categories must be
in the taxonomy. Skills are matched by `content_hash`. A prediction file for
the full 500-skill sample is fine; extra skills are ignored.

A skill with no prediction, or with `status: "error"`, is **skipped for that
classifier** and counted under "Skipped" in the report. It is never treated as
"other".

## Outputs

| File | Contents |
|---|---|
| `error_analysis.md` | Readable report with tables and example skills |
| `error_analysis.json` | Every finding, including all skill IDs and the AI's explanations |
| `errors.csv` | One row per skill and classifier: truth, predicted, false positives, false negatives, Jaccard, exact match |

## How each issue task is covered

**1. False positives and false negatives.** A false positive is a category the
classifier predicted that the human did not assign. A false negative is a human
category the classifier missed. The report gives totals, plus counts and skill
IDs per category, for each classifier. (Section 1)

**2 and 3. AI better than keyword, and keyword better than AI.** Each skill is
scored per classifier by Jaccard similarity between predicted and human label
sets: `|intersection| / |union|`, where 1.0 is an exact match and 0.0 means no
overlap. A classifier is "better" on a skill when its score is higher. Skills are
listed with the largest gaps first, including the AI's explanation and the
keywords that fired, so the cause can be read directly. Ties are counted as
"both exactly right" or "both equally wrong". (Sections 2 and 3)

**4. Frequently confused categories.** For each skill with both a miss and a
wrong guess, every (missed human label -> wrongly predicted label) pair is
counted. For example, human `debugging` predicted as `testing` gives
`debugging -> testing`. Skills that only lose or only gain a label do not count,
since that is an omission or addition, not a confusion. The report also lists
category pairs humans assign together most often, which shows natural overlap
rather than error. (Section 4)

**5. Ambiguous or multi-purpose skills.** Skills are flagged, possibly several
ways, and sorted so the most-flagged come first:

| Flag | Meaning |
|---|---|
| `multi_label` | Humans assigned two or more categories |
| `classifiers_disagree` | AI and keyword predictions differ |
| `both_wrong` | Neither classifier matched the human labels exactly |
| `keyword_broad` | The keyword baseline fired three or more categories |
| `ai_other_vs_human`, `keyword_other_vs_human` | The classifier says "other" and the human does not, or the reverse |

Annotator notes from the labeling step are included when present.
(Section 5)

**6. Error patterns and improvements.** Per classifier: average labels
predicted versus human average, number of skills over- and under-predicted,
partially correct versus completely wrong skills, and wrong or missed "other".
For the keyword baseline it also lists noisy keywords: those producing at least
two false positives and more false positives than correct hits. The
"suggestions" are generated from these numbers, for example low recall on a
category, over-prediction of a category, a noisy keyword to remove, or a
confused pair whose boundary needs clarifying. (Section 6)

Patterns and suggestions need at least two occurrences (`MIN_PATTERN_COUNT`),
so one-off errors do not appear as patterns.

## Interpreting results

The suggestions are leads, not conclusions. Read the example skills behind each
one before acting on it. The error analysis will also show human labeling
inconsistency: a "confusion" may mean the guidelines are unclear, not that the
classifier is wrong. Each skill has one annotator, so there is no
inter-annotator agreement to check this against.

The written summary of common error patterns for the research paper still has
to be done by a person, using this report.

## Tests

`tests/test_error_analysis.py` checks Jaccard scoring, the known false
positive/negative totals and comparison lists on the demo data, skipping of
failed predictions, and that `--demo` writes the three output files.
