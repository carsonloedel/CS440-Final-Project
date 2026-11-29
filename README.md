# AI-Based Classification of Agent Skills

CS440 Final Project | Colorado State University | Fall 2026

## Team Members

- Gegee Tsogtbaatar
- Aiden Ochoa
- Carson Loedel

## Project Overview

This project investigates how AI can be used to classify agent skills based on their purpose.

Using the GitSkills dataset from the MSR 2027 Mining Challenge, we analyze `SKILL.md` files and classify them into 11 categories (testing, debugging, documentation, deployment, code quality, security, data analysis, development, agent workflow, non-software, other). The categories are defined in `config/categories.yaml`.

Skills may belong to multiple categories.

We compare an AI-based classifier (a local LLM run through Ollama) against a keyword-based baseline. Both are scored against 270 manually labeled evaluation skills using precision, recall, and F1.

### Headline results (270 evaluation skills)

| Classifier | Micro-F1 | Macro-F1 | Exact match |
|---|---|---|---|
| Keyword baseline | 0.361 | 0.329 | 0.107 |
| AI (`qwen3.5:4b`) | 0.604 | 0.536 | 0.241 |

Full results are in `results/evaluation_final/`. Each skill has one human annotator, so these scores carry no inter-annotator agreement measure.

## Research Questions

1. What are the most common purposes of agent skills?
2. How accurately can an AI model classify agent skills compared to a keyword-based baseline?
3. What types of classification errors occur most frequently?

## Dataset

We use the GitSkills dataset provided for the MSR 2027 Mining Challenge.

Sample dataset: https://github.com/giuseppedestefanis/gitskills-sample

Full dataset: https://huggingface.co/datasets/mvaccargiu/gitskills

### Dataset Exploration

The sample is stored in SQLite format and contains:

- 29,786 SKILL.md file occurrences
- 13,000 unique skill contents
- 4 main tables: `artifacts`, `repos`, `artifact_siblings`, and `mining_runs`

The `artifacts` table contains the primary information needed for classification, including:

- `file_sha`: Hash identifying file content
- `name`: Skill name
- `description`: Skill description
- `content`: Full SKILL.md content
- `dedup_primary`: Identifies representative records for unique skill contents

Initial exploration confirmed that the dataset contains skills with different purposes, including testing, development, documentation, and non-software tasks.

Some skills have missing names or descriptions, and some contain non-English content. These cases are handled during preprocessing.

The downloaded SQLite database is excluded from version control (`*.db` is git-ignored).

## Requirements

- Python 3.10 or newer, and pip
- Python packages in `requirements.txt`: `pandas`, `numpy`, `pyyaml`, `scikit-learn`, `matplotlib`, `seaborn`, `python-dotenv`, `pytest`
- [Ollama](https://ollama.com/download) and the `qwen3.5:4b` model, only to **regenerate** AI predictions. A 4B-parameter model needs a few GB of free RAM or VRAM, and the full 270-skill run takes a while.
- No API key or internet connection is needed after setup.

Everything except the AI classifier runs without Ollama. The repository already contains the 500-skill sample, the human labels, and the saved predictions and results, so you can reproduce the scores without the raw database or a model (see [Quick reproduction](#quick-reproduction)).

## Setup

Clone the repository and create a virtual environment:

```bash
git clone https://github.com/carsonloedel/CS440-Final-Project.git
cd CS440-Final-Project
python -m venv .venv
```

Activate it:

```powershell
# Windows PowerShell
.\.venv\Scripts\Activate.ps1
```

```bash
# macOS / Linux
source .venv/bin/activate
```

Install the dependencies and run the tests to confirm the setup:

```bash
python -m pip install -r requirements.txt
python -m pytest -q
```

The tests use invented data and temporary files. They need no database, no Ollama, and no network.

The commands below use `python`, which assumes the environment is activated. On Windows you can use `.\.venv\Scripts\python.exe` instead.

## Obtaining and Preparing the Dataset

The raw database is not in the repository. You only need it to rebuild the sample from scratch.

1. Download the SQLite database from the [sample repository](https://github.com/giuseppedestefanis/gitskills-sample) (or the [full dataset](https://huggingface.co/datasets/mvaccargiu/gitskills)).
2. Save it as `data/raw/agent_skills_sample.db` (the directory is git-ignored).
3. Extract and sample the skills:

```bash
python src/skill_extraction.py
```

This keeps one row per unique content (`dedup_primary = 1`), drops empty or invalid content, fills in missing names and descriptions from the YAML frontmatter or path, computes a SHA-256 `content_hash`, and draws a seeded random sample. By default this writes:

- `data/processed/skills_sample_500_seed42.csv`, the 500-skill input used by both classifiers
- `data/processed/skills_sample_500_seed42_report.json`, a record of what was dropped

Options: `--sample-size N`, `--seed N`, `--no-sample` (keep all valid unique skills), `--format csv|jsonl|both`, `--db PATH`, `--out-dir PATH`. The default (500 skills, seed 42) reproduces the committed CSV regardless of database row order.

To explore the raw database first, run `python src/explore_dataset.py`.

## Keyword-Based Classifier

The baseline matches the keywords in `config/keywords.yaml` against each skill's name, description, and content. A category is assigned when at least `--min-matches` distinct keywords match (default 2).

```bash
python src/keyword_classifier.py     --input data/processed/skills_sample_500_seed42.csv     --output results/keyword_classification.jsonl
```

Options: `--input`, `--output`, `--keywords`, `--min-matches`. The command prints the number of skills assigned to each category. Each output line holds the skill `name`, `content_hash`, `categories`, and the `matched_keywords` that triggered each category. It needs no model and runs in seconds.

## AI-Based Classifier

The AI classifier runs locally through Ollama using `qwen3.5:4b`. It requires no API key.

Install and open [Ollama](https://ollama.com/download), then download the model:

```bash
ollama pull qwen3.5:4b
```

Run a five-skill example:

```bash
python src/ai_classifier.py --limit 5 --output results/ai_example.jsonl
```

Use `--limit 0` to process the complete input CSV. Use `--input` to choose a different CSV. Choose a new output filename for each run.

The classifier reads skill names, descriptions, and content, then assigns one or more categories from `config/categories.yaml`. Model settings and the classification prompt are stored in `config/ai_classifier.yaml`. The temperature is 0 and the seed is fixed, but model output can still vary slightly between machines and Ollama versions.

Predictions are saved as JSON Lines. Failed classifications have `status: "error"` and no category prediction. Long inputs are shortened to the configured budget, with affected fields recorded in `truncated_fields`.

Each run creates a `.meta.json` file containing the prompt, taxonomy, configuration, model digest, and input identifier for reproducibility.

## Manual Reference Labels

There are 300 manually labeled skills split among Gegee, Aiden, and Carson. Each person
labels 10 practice skills and 90 evaluation skills using the shared guidelines
in `data/labels/labeling_guidelines.md`.

See the [team labeling README](data/labels/team/README.md) for setup,
commands for each person, how to share progress, and the team checkpoint.

Assignments and progress are stored in `data/labels/team/`. Each person uses
their own name and saves only their assigned CSV:

```powershell
.\.venv\Scripts\python.exe src/manual_labeling.py label --annotator Gegee --split pilot
.\.venv\Scripts\python.exe src/manual_labeling.py check
```

Repeat the label command to resume. Enter `?` for an uncertain case, or `q`
to stop. The command calls the practice group `pilot`. After everyone finishes
their practice labels, the coordinator collects the three CSVs and runs `freeze`
to save the agreed rules. Everyone then uses `--split evaluation`.
See the guidelines for the complete workflow and export commands.

Each skill has one assigned annotator; these assignments do not measure
inter-annotator agreement. Final scoring uses only the 270 evaluation labels.

## Evaluation

The evaluator compares the keyword baseline and the AI classifier against the same held-out human labels, matching skills by `content_hash`. It reports per-category precision, recall, and F1, plus micro-F1, macro-F1, exact-match accuracy, and Hamming loss. Final scoring uses only the 270 evaluation labels; the 30 practice labels are excluded.

### Quick reproduction

This reproduces the reported scores from the committed labels and predictions. It needs no raw database and no Ollama:

```bash
python src/evaluate_classifiers.py \
    --labels data/labels/team/evaluation_labels.jsonl \
    --selection data/labels/team/selection.json \
    --predictions keyword=results/keyword_evaluation.jsonl \
    --predictions ai=results/ai_evaluation.jsonl \
    --out results/evaluation_repro
```

Use a new `--out` directory each time, because existing directories are preserved. Compare `results/evaluation_repro/summary.csv` with `results/evaluation_final/summary.csv`.

### Full reproduction (regenerating predictions)

1. Set up the environment and prepare the 500-skill sample (see above).
2. Build a CSV that contains only the 270 evaluation skills, without labels. The snippet is in the [evaluation guide](docs/evaluation.md). It writes `data/processed/skills_evaluation.csv`.
3. Generate predictions:

```bash
python src/keyword_classifier.py --input data/processed/skills_evaluation.csv --output results/keyword_evaluation_new.jsonl
python src/ai_classifier.py --input data/processed/skills_evaluation.csv --limit 0 --output results/ai_evaluation_new.jsonl
```

4. Run the evaluator with `--predictions keyword=...` and `--predictions ai=...` pointing at the new files, as in the quick reproduction.

Keep the `.meta.json` file beside the AI predictions. Do not tune prompts or keyword rules on the final evaluation scores. AI results can differ slightly from the committed run if your Ollama version or hardware differs. Keyword results are deterministic.

To try the evaluator on four invented examples (no data or model needed):

```bash
python src/evaluate_classifiers.py --demo --out results/evaluation_demo
```

See the [evaluation guide](docs/evaluation.md) for metric definitions, missing-prediction handling, and output formats.

## Category Distribution

This step counts predicted categories, calculates percentages, finds category pairs that occur together, and writes CSV reports, PNG charts, and a summary. These reports describe predictions, not accuracy.

```bash
python src/category_distribution.py --name keyword --out results/category_distribution_keyword_new
python src/category_distribution.py --demo --out results/category_distribution_demo
```

The first command uses the keyword predictions for the 500-skill sample. Use `--source` and `--predictions` to analyse other files, for example the AI predictions. See the [category distribution guide](docs/category_distribution.md) for counting rules, coverage checks, and how to interpret overlap.

## Error Analysis

This analysis examines the mistakes of both classifiers: false positives and negatives, skills where one classifier beats the other, frequently confused categories, ambiguous multi-purpose skills, and common error patterns with suggested improvements.

```bash
python src/error_analysis.py \
    --ai results/ai_evaluation.jsonl \
    --keyword results/keyword_evaluation.jsonl \
    --out results/error_analysis_repro
```

Try it on invented examples with `python src/error_analysis.py --demo --out results/error_analysis_demo`. See the [error analysis guide](docs/error_analysis.md) for outputs and computation, and [error analysis findings](docs/error_analysis_findings.md) for the written conclusions.

## Project Structure

```
config/        categories.yaml, keywords.yaml, ai_classifier.yaml (taxonomy, keywords, prompt and model settings)
data/
  raw/         downloaded SQLite database (git-ignored)
  processed/   500-skill sample CSV and its report
  labels/      labeling guidelines and team labels (evaluation_labels.jsonl is the 270-skill reference)
docs/          guides for evaluation, category distribution, error analysis, and pipeline testing
paper/         research paper and related materials
results/       predictions, evaluation reports, charts, and error analysis
src/           skill_extraction.py, keyword_classifier.py, ai_classifier.py, manual_labeling.py,
               evaluate_classifiers.py, category_distribution.py, error_analysis.py, explore_dataset.py
tests/         pytest suite (invented data; no database or Ollama needed)
```

### Output files

| Path | Contents |
|---|---|
| `results/keyword_evaluation.jsonl`, `results/ai_evaluation.jsonl` | Per-skill predictions for the 270 evaluation skills (`content_hash`, `categories`; the AI file also has `status`) |
| `results/keyword_classification.jsonl` | Keyword predictions for the 500-skill sample |
| `results/ai_evaluation.meta.json` | Prompt, taxonomy, config, and model digest for the AI run |
| `results/evaluation_final/` | `summary.csv`, `per_category.csv`, `report.json` (scores, checksums, versions) |
| `results/category_distribution_*/` | `category_frequencies.csv/.png`, `cooccurrence.csv/.png`, `labels_per_skill.csv`, `report.json`, `summary.md` |
| `results/error_analysis_final/` | `error_analysis.md/.json` and `errors.csv` |

## Research Target

MSR 2027 Mining Challenge

https://2027.msrconf.org/track/msr-2027-mining-challenge
