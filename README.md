# AI-Based Classification of Agent Skills

CS440 Final Project | Colorado State University | Fall 2026

## Team Members

- Gegee Tsogtbaatar
- Aiden Ochoa
- Carson Loedel

## Project Overview

This project investigates how AI can be used to classify agent skills based on their purpose.

Using the GitSkills dataset from the MSR 2027 Mining Challenge, we will analyze `SKILL.md` files and classify them into categories such as testing, debugging, documentation, and deployment.

Skills may belong to multiple categories.

We will compare an AI-based classifier against a keyword-based baseline using manually labeled examples and evaluation metrics such as precision, recall, and F1 score.

## Research Questions

1. What are the most common purposes of agent skills?
2. How accurately can an AI model classify agent skills compared to a keyword-based baseline?
3. What types of classification errors occur most frequently?

## Dataset

We will use the GitSkills dataset provided for the MSR 2027 Mining Challenge.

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

Some skills have missing names or descriptions, and some contain non-English content. These cases will be considered during preprocessing and classification.

The downloaded SQLite database is excluded from version control. Instructions for obtaining the dataset are provided above.

## Project Structure

- `src/`: Python source code
- `data/`: Processed datasets and manually labeled examples
- `tests/`: Automated tests
- `results/`: Evaluation results and visualizations
- `config/`: Classification categories and model configurations
- `paper/`: Research paper and related materials

## Installation

### Requirements

- Python 3.10 or newer
- pip

### Setup

Clone the repository:

```bash
git clone https://github.com/carsonloedel/CS440-Final-Project.git
cd CS440-Final-Project
```

Create a virtual environment:

```bash
python -m venv .venv
```

Activate the environment on Windows:

```powershell
.\.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

## AI-Based Classifier

The AI classifier runs locally through Ollama using `qwen3.5:4b`. It requires no API key.

Install and open [Ollama](https://ollama.com/download), then download the model:

```powershell
ollama pull qwen3.5:4b
```

Run a five-skill example:

```powershell
.\.venv\Scripts\python.exe src/ai_classifier.py --limit 5 --output results/ai_example.jsonl
```

Use `--limit 0` to process the complete input CSV. Choose a new output filename for each run.

The classifier reads skill names, descriptions, and content, then assigns one or more categories from `config/categories.yaml`. Model settings and the classification prompt are stored in `config/ai_classifier.yaml`.

Predictions are saved as JSON Lines. Failed classifications have `status: "error"` and no category prediction. Long inputs are shortened to the configured budget, with affected fields recorded in `truncated_fields`.

Each run creates a `.meta.json` file containing the prompt, taxonomy, configuration, model digest, and input identifier for reproducibility.

Run the tests:

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

Classification accuracy will be evaluated separately using manually labeled examples.

## Manual Reference Labels

Issue #7 uses 300 skills split among Gegee, Aiden, and Carson. Each person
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

Issue #8 compares the keyword baseline and AI classifier against the same
held-out human labels, matching skills by `content_hash`. It reports per-category
precision, recall, and F1, plus micro-F1 and macro-F1, and exports CSV results.

Try the evaluator now using invented examples (no model calls or human labels):

```powershell
.\.venv\Scripts\python.exe src/evaluate_classifiers.py --demo --out results/evaluation_demo
```

After issue #7 is complete, use the 270 exported evaluation labels for the real
comparison. Practice skills are excluded. See the [evaluation guide](docs/evaluation.md)
for prediction commands, scoring, missing-prediction handling, and output formats.

## Category Distribution

Issue #9 counts predicted categories, calculates percentages, identifies category
pairs that appear together, and generates CSV reports, PNG charts, and a summary.
It can run on the existing keyword predictions before manual labeling finishes.

Try the invented-data demonstration:

```powershell
.\.venv\Scripts\python.exe src/category_distribution.py --demo --out results/category_distribution_demo
```

Run on the existing keyword predictions:

```powershell
.\.venv\Scripts\python.exe src/category_distribution.py --name keyword --out results/category_distribution_keyword
```

These reports describe classifier predictions, not accuracy. See the
[category distribution guide](docs/category_distribution.md) for counting rules,
coverage checks, AI reports, and how to interpret category overlap.

## Error Analysis

This analysis examines the mistakes made by the keyword baseline and the AI classifier:
false positives and negatives, skills where one classifier beats the other,
frequently confused categories, ambiguous multi-purpose skills, and common error
patterns with suggested improvements.

Try it now using invented examples (no model calls or human labels):

```powershell
.\.venv\Scripts\python.exe src/error_analysis.py --demo --out results/error_analysis_demo
```

After issue #7 is complete, run it on the 270 evaluation labels. See the
[error analysis guide](docs/error_analysis.md) for commands, outputs, and how
each result is computed.

## Research Target

MSR 2027 Mining Challenge

https://2027.msrconf.org/track/msr-2027-mining-challenge
