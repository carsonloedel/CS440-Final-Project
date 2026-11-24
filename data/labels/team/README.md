# Team labeling: issue #7

Gegee, Aiden, and Carson each label **100 different skills**: 10 practice
skills followed by 90 evaluation skills. The team uses one shared
selection and one set of category definitions. No AI model runs during labeling.

The commands call the practice group `pilot`. The `freeze` command saves
the team's agreed labeling rules before evaluation begins.

## Read first

- [Labeling guidelines](../labeling_guidelines.md): how to choose labels.
- [Category definitions](../../../config/categories.yaml): the 11 allowed categories.
- [Project setup](../../../README.md#installation): Python dependencies.

Run all commands below from the repository root. The 500-skill source CSV is
already tracked in the repository; this task does not require the raw database.
Use the existing team files. Do not run `prepare` or `assign` on your own
computer to generate a different selection.

## Get the shared setup

Once the setup pull request has merged, update your local copy:

```powershell
git switch main
git pull --ff-only
```

Use an existing Python environment with the project dependencies, or create one:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```


Before starting, commit or otherwise preserve unrelated local work. Create
your own labeling branch. For example, Aiden uses:

```powershell
git switch -c labels/aiden-practice
```

Gegee and Carson can use `labels/gegee-practice` and `labels/carson-practice`.

## Your file and first 10 skills

Run only the command for your own name:

**Gegee** saves to `data/labels/team/annotations_gegee.csv`:

```powershell
.\.venv\Scripts\python.exe src/manual_labeling.py label --annotator Gegee --split pilot
```

**Aiden** saves to `data/labels/team/annotations_aiden.csv`:

```powershell
.\.venv\Scripts\python.exe src/manual_labeling.py label --annotator Aiden --split pilot
```

**Carson** saves to `data/labels/team/annotations_carson.csv`:

```powershell
.\.venv\Scripts\python.exe src/manual_labeling.py label --annotator Carson --split pilot
```

The program displays the name, description, full skill text, and category
definitions. Enter category ids at the program's prompt, for example
`testing;debugging`. Press Enter at the notes prompt when no note is needed.
Three or more labels require a justification in notes.

- `?`: flag an uncertain skill, then add a note explaining the uncertainty.
- `q`: stop at the category prompt. Completed or flagged rows are already saved.
- Repeat your label command to resume pending skills.

Keep classifier predictions hidden while assigning human labels. Work only
on your own CSV; the program updates only the named person's file.

## Review and check progress

Replace `Aiden` below with your own name:

```powershell
.\.venv\Scripts\python.exe src/manual_labeling.py review --annotator Aiden --split pilot
.\.venv\Scripts\python.exe src/manual_labeling.py check --annotator Aiden
```

`review` revisits uncertain cases. Before sharing your practice labels, the
practice group (shown as `pilot`) should have 10 done, zero uncertain, and zero pending.

## Share your practice labels

Commit only your own CSV on your labeling branch. For example:

```powershell
git add data/labels/team/annotations_aiden.csv
git commit -m "Label Aiden's 10 practice skills"
git push -u origin labels/aiden-practice
```

Open a pull request into `main`. Gegee and Carson use their own CSV filenames
and branch names. Preserve the selection manifest and teammates' files.

## Team checkpoint before evaluation

Everyone first completes their 10 practice skills. Discuss how to interpret
the guidelines and resolve unclear cases. These are different skills, so
this discussion does not measure agreement on independent duplicate labels.

Once everyone's practice labels are on `main`, the coordinator updates their
local copy, creates a branch, and checks the entire team:

```powershell
git switch main
git pull --ff-only
git switch -c labels/confirm-guidelines
.\.venv\Scripts\python.exe src/manual_labeling.py check
```

All three people must have 10 completed practice labels. Once the team agrees
on the labeling rules, the coordinator saves a shared copy of those rules:

```powershell
.\.venv\Scripts\python.exe src/manual_labeling.py freeze
git add data/labels/team/frozen_guidelines.json
git commit -m "Confirm shared labeling guidelines"
git push -u origin labels/confirm-guidelines
```

If the team revised `data/labels/labeling_guidelines.md` or
`config/categories.yaml`, include those changes in that same pull request.
Merge this update into `main` so everyone has the same agreed rules.

## Label your remaining 90 skills

Once the agreed labeling rules are saved on `main`, pull the update and
create a branch for your remaining 90 skills. For example, Aiden runs:

```powershell
git switch main
git pull --ff-only
git switch -c labels/aiden-evaluation
.\.venv\Scripts\python.exe src/manual_labeling.py label --annotator Aiden --split evaluation
.\.venv\Scripts\python.exe src/manual_labeling.py review --annotator Aiden --split evaluation
.\.venv\Scripts\python.exe src/manual_labeling.py check --annotator Aiden
```

Gegee and Carson replace the annotator and branch names with their own.
Stop and resume as needed. Each person completes 90 evaluation skills, then
commits their own CSV and opens another pull request into `main`.

## Final export: coordinator

After all completed evaluation CSVs have merged, update from `main` and run:

```powershell
.\.venv\Scripts\python.exe src/manual_labeling.py check
.\.venv\Scripts\python.exe src/manual_labeling.py export
```

Export requires all 300 annotations to be done. It creates:

- `pilot_labels.jsonl`: 30 practice labels, kept as development data.
- `evaluation_labels.jsonl`: 270 reference labels for final scoring.
- `annotation_report.json`: counts, annotators, and methodology limitations.

Create a pull request for the exports and final labeling records. This is
when issue #7 can be completed; the initial setup alone does not complete it.

Every skill has one assigned human annotator. There is no independently
double-labeled overlap, so inter-annotator agreement is not measured.
