# Team human-labeling guidelines

## Purpose and limits

Create human reference labels for comparing the AI and keyword classifiers.
Gegee, Aiden, and Carson each label 100 different skills. Each skill has one
assigned annotator. There is no independently double-labeled overlap, so do
not report inter-annotator agreement or describe the labels as objectively certain.

## Selection and splits

The study selects 300 unique skills: 30 practice and 270 evaluation examples.
Each person receives 10 practice and 90 evaluation examples. Assignments do not
overlap. Everyone uses the same taxonomy and these same guidelines.
Prior taxonomy-review examples and the earlier AI development run are reserved
for development. This is a conservative exclusion: producing a prediction
alone does not contaminate an evaluation example.

Use the practice examples to clarify these instructions together. Everyone
finishes and resolves their 10 practice examples, then the team discusses how
to interpret the guidelines. A coordinator collects the three updated CSVs
and saves the agreed category definitions and guidelines using `freeze`.
Share that saved copy before labeling evaluation examples. Do not tune the
classifiers on evaluation examples.

## Assigning labels

1. Read the name and description, then inspect the full skill content.
2. Use the exact category ids and definitions in config/categories.yaml.
3. Label MAIN purposes, not tasks mentioned incidentally. Mentioning tests
   does not automatically make a skill a testing skill.
4. Assign every applicable main-purpose label. Most skills need one or two.
   Add a justification in notes if assigning three or more.
5. Use other only when none of the defined categories applies or the skill's
   purpose is too unclear. Never combine other with another category.
6. Enter category ids separated by semicolons, such as testing;debugging.
   The software validates the ids but does not choose labels for you.
7. Keep model predictions and matched keywords hidden while labeling. Do not
   ask a language model to assign or suggest these human reference labels.
8. For non-English text, judge its meaning. If you cannot interpret it
   reliably, flag it as uncertain and explain why rather than guessing.
9. Use ? to flag an uncertain case and add a note. Resolve flagged cases
   using the existing definitions before exporting the final labels.
10. Record brief evidence or reasoning for borderline decisions in notes.

## Examples of decisions

- A skill mainly about running tests and fixing failures: testing;debugging.
- A React skill that mentions running tests as a final check: development.
- Linting, formatting, or general performance work: code_quality.
- Agent memory, dispatch, or context management: agent_workflow.
- A scientific data-analysis workflow: data_analysis;non_software.
- Integrating an LLM API into an application: development, unless model
  training, evaluation, or serving is itself a main purpose.

## Consistency and final evaluation

Work in manageable sessions and revisit uncertain cases after a break.
During practice, record any clarifications here before saving the shared rules. If a final
evaluation case remains ambiguous, record the reason for the chosen label
under the agreed definitions. Do not silently revise the taxonomy to fit
evaluation results. Document any later protocol change separately.

Only evaluation_labels.jsonl is used for final scoring. Practice labels are
development data. Report the evaluated sample size, assignments across three
annotators, lack of independent overlap, sampling procedure, and limitations.

## Files and commands

The shared study is in `data/labels/team/`. Use the [team labeling README](team/README.md)
for setup, commands for each annotator, saving and resuming, sharing CSVs,
the practice checkpoint, saving the agreed guidelines, and final export.
