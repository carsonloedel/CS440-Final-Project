# Classification evaluation — issue #8

This script compares the keyword baseline and AI classifier with the same
held-out human reference labels. It supports skills with multiple categories.
It reads existing predictions; it does not call Ollama or change any labels.

## What can run now

Install the project's existing requirements if needed:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Run the tests and a small demonstration:

```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe src/evaluate_classifiers.py --demo --out results/evaluation_demo
```

The demonstration uses four invented skills and four category IDs. It reads no
project data and makes no model calls. Its outputs are marked `synthetic_demo`.
They are examples of the report format, not research results. `example_a` has
micro-F1 0.6667 and macro-F1 0.4500; `example_b` has both scores equal to 1.
Choose a new output directory when rerunning; existing directories are preserved.

## Real evaluation — after issue #7 is complete

Do not use practice labels or unfinished annotation CSVs as reference labels.
Finish all three people's 90 evaluation skills and resolve uncertain labels.
The labeling workflow must already have saved the agreed labeling rules.

The coordinator exports the completed labels:

```powershell
.\.venv\Scripts\python.exe src/manual_labeling.py check
.\.venv\Scripts\python.exe src/manual_labeling.py export
```

This creates `data/labels/team/evaluation_labels.jsonl` with the 270 evaluation
skills. The separate 30 practice labels are excluded from final scoring.

Both classifiers need predictions for all 270 evaluation IDs. A prediction file
for the full 500-skill source sample is also accepted: extra predictions are
counted in the report and excluded from scoring. Predictions must use the
current taxonomy and one configuration/run per file. Keep the AI run's metadata
file alongside its predictions for the research report.

To avoid another full 500-skill AI run, create a CSV containing only evaluation
inputs. Run the following from the project root **after labeling is finished**:

```powershell
@'
import csv
import json
from pathlib import Path

from src.manual_labeling import read_source

label_path = Path("data/labels/team/evaluation_labels.jsonl")
labels = [json.loads(line) for line in label_path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
ids = {row["content_hash"] for row in labels}
if not labels or len(ids) != len(labels) or any(row["split"] != "evaluation" for row in labels):
    raise SystemExit("Expected unique exported evaluation labels")
source = read_source(Path("data/processed/skills_sample_500_seed42.csv"))
rows = [row for row in source if row["content_hash"] in ids]
if len(rows) != len(ids):
    raise SystemExit("Some evaluation skills are missing from the source CSV")
output = Path("data/processed/skills_evaluation.csv")
with output.open("x", encoding="utf-8", newline="") as stream:
    writer = csv.DictWriter(stream, fieldnames=["name", "description", "content", "content_hash"])
    writer.writeheader()
    writer.writerows({key: row[key] for key in writer.fieldnames} for row in rows)
print(f"Saved {len(rows)} evaluation inputs to {output}")
'@ | .\.venv\Scripts\python.exe -
```

The CSV contains skill inputs without human category labels. It is a generated
local file; it does not need to be committed. The command preserves an existing
CSV instead of overwriting it.

Generate predictions, keeping human labels out of the classifier inputs:

```powershell
.\.venv\Scripts\python.exe src/keyword_classifier.py --input data/processed/skills_evaluation.csv --output results/keyword_evaluation.jsonl
.\.venv\Scripts\python.exe src/ai_classifier.py --input data/processed/skills_evaluation.csv --limit 0 --output results/ai_evaluation.jsonl
```

The AI step still takes time because it runs a model for each of the 270 skills.
The metrics step is quick and does not run the model again. If you already have
complete, compatible predictions, use those files instead of regenerating them.

Run the comparison (PowerShell backticks continue the command):

```powershell
.\.venv\Scripts\python.exe src/evaluate_classifiers.py `
    --labels data/labels/team/evaluation_labels.jsonl `
    --selection data/labels/team/selection.json `
    --predictions keyword=results/keyword_evaluation.jsonl `
    --predictions ai=results/ai_evaluation.jsonl `
    --out results/evaluation_final
```

Do not tune prompts or keyword rules using these final evaluation scores, then
present another run on the same examples as an untouched held-out evaluation.
Use development/practice examples for tuning and document any prior exposure.

## Output files

- `summary.csv`: one row per classifier, with micro/macro precision, recall and
  F1, exact-match accuracy, Hamming loss, and prediction coverage.
- `per_category.csv`: precision, recall, F1, reference support, and TP/FP/FN/TN
  counts for each category and classifier.
- `report.json`: the same results plus input checksums, category order, policy,
  Python/scikit-learn versions, implementation checksum, missing/failed IDs,
  model/run identifiers, and timestamp.

Match rows using `content_hash`, not names or file order. The reference IDs must
exactly match the manifest's full evaluation selection. Practice rows, duplicate
IDs, unknown or duplicate category IDs, and `other` mixed with another category
are rejected. Error rows use `status: "error"` with null/empty categories.
The keyword baseline's missing `status` field is interpreted as a successful
prediction. AI files containing mixed model/run identifiers are rejected.

Reports record prediction-file checksums, not the entire AI prompt/configuration.
Keep the original `.meta.json` files to document those details. A checksum does
not prove that a classifier was never tuned on evaluation examples.

## How to read the metrics

- **Precision:** among predicted assignments to a category, how many were correct?
- **Recall:** among human assignments to a category, how many were found?
- **F1:** the harmonic mean of precision and recall.
- **Micro-F1:** pools true positives, false positives and false negatives across
  all categories before calculating F1.
- **Macro-F1:** averages the individual category F1 scores, giving every category
  equal weight. It is not calculated from macro precision and macro recall.
- **Support:** how many reference skills have that category. A multi-label skill
  contributes support to more than one category.
- **Exact-match accuracy:** the fraction of skills whose entire predicted label
  set matches the reference label set.
- **Hamming loss:** the fraction of skill/category decisions that are wrong;
  lower is better.

The real run always uses all IDs in `config/categories.yaml`, in that order.
Undefined precision/recall/F1 values are reported as zero (`zero_division=0`).
Categories with no reference examples still appear in the report and in macro
averages. Inspect their support: even perfect predictions for represented
categories can have macro-F1 below 1 when other categories have no examples.

These conventions follow the [scikit-learn precision/recall/F-score API](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.precision_recall_fscore_support.html).

## Missing or failed predictions

The default command stops without writing a report if either classifier is
missing an evaluation skill or has an error for one. Fix prediction coverage
before reporting the final comparison. Never turn API/model failures into
`other`, and do not compare each model on a different successful subset.

For diagnosis only, add `--allow-incomplete` to the comparison command and use a
new output directory. Every reference skill remains in the denominator.
Missing/failed predictions receive an empty prediction set and therefore false
negatives for their reference labels. This does not invent an `other` label.
Coverage and affected IDs are saved in the report. Such scores describe an
incomplete run and should not be presented as the final classifier comparison.

## Files to commit

Commit the evaluator, its tests, this guide, and the README update. The demo
reports, temporary input CSV, and trial prediction files do not need to be
committed. Decide with the team which final reports/predictions to archive for
the submitted experiment. This implementation does not change `.gitignore`.

Each skill currently has one assigned human annotator. Evaluation scores depend
on those annotations; the dataset does not provide a measure of inter-annotator
agreement.
