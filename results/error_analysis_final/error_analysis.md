# Classifier error analysis

Reference skills: 270. Skipped (no usable prediction): AI 0, keyword 0.

## 1. False positives and false negatives

| Classifier | False positives | False negatives | Exact match | Mean Jaccard |
|---|---|---|---|---|
| ai | 242 | 77 | 24.1% | 0.515 |
| keyword | 579 | 122 | 10.7% | 0.282 |

### ai: per category

| Category | Human support | FP | FN |
|---|---|---|---|
| testing | 8 | 16 | 0 |
| debugging | 6 | 1 | 4 |
| documentation | 23 | 48 | 3 |
| deployment | 22 | 13 | 6 |
| code_quality | 32 | 7 | 12 |
| security | 18 | 11 | 3 |
| data_analysis | 21 | 11 | 7 |
| development | 57 | 64 | 11 |
| agent_workflow | 51 | 31 | 13 |
| non_software | 72 | 40 | 8 |
| other | 10 | 0 | 10 |

### keyword: per category

| Category | Human support | FP | FN |
|---|---|---|---|
| testing | 8 | 56 | 0 |
| debugging | 6 | 30 | 2 |
| documentation | 23 | 45 | 8 |
| deployment | 22 | 45 | 8 |
| code_quality | 32 | 42 | 9 |
| security | 18 | 54 | 3 |
| data_analysis | 21 | 11 | 13 |
| development | 57 | 118 | 12 |
| agent_workflow | 51 | 135 | 4 |
| non_software | 72 | 19 | 56 |
| other | 10 | 24 | 7 |

## 2. AI better than keyword (165 skills)

| Skill | Human | AI | Keyword |
|---|---|---|---|
| interview-coach | non_software | non_software | agent_workflow |
| thin-film-bandgap-engineering | non_software | non_software | code_quality |
| volcengine-video-generate | non_software | non_software | agent_workflow, development, security |
| sns-patterns | non_software | non_software | other |
| verk | agent_workflow | agent_workflow | other |
| Strong's Concordance Lookup | non_software | non_software | agent_workflow |
| mfe-waves | non_software | non_software | development |
| cafci-fondos-comunes-argentina | data_analysis, non_software | data_analysis, non_software | agent_workflow, development |
| Customer Feedback Aggregation | data_analysis, non_software | data_analysis, non_software | development |
| sneaker-product-editor | non_software | non_software | other |

_155 more in error_analysis.json._

## 3. Keyword better than AI (41 skills)

| Skill | Human | AI | Keyword |
|---|---|---|---|
| workflows-compound | other | agent_workflow | other |
| discover | agent_workflow | non_software | agent_workflow |
| exfiltration-review | agent_workflow | security | agent_workflow |
| writeup-mantissts | other | documentation, non_software | other |
| example-skill | agent_workflow | development, documentation | agent_workflow |
| f-rha-use-local-storage | other | development | other |
| file-retrieval | agent_workflow | development, non_software | agent_workflow |
| orca-benchmark | agent_workflow | agent_workflow, testing | agent_workflow |
| doctor | agent_workflow | agent_workflow, non_software | agent_workflow |
| nereid | agent_workflow | agent_workflow, development | agent_workflow |

_31 more in error_analysis.json._

Tied: 8 both exactly right, 56 both equally wrong.

## 4. Frequently confused categories

Human label missed -> category predicted instead.

### ai

| Human label | Predicted instead | Count |
|---|---|---|
| agent_workflow | development | 7 |
| code_quality | documentation | 6 |
| non_software | agent_workflow | 6 |
| other | development | 6 |
| data_analysis | development | 6 |
| agent_workflow | non_software | 5 |
| code_quality | development | 5 |
| development | non_software | 4 |
| other | documentation | 4 |
| non_software | development | 4 |

### keyword

| Human label | Predicted instead | Count |
|---|---|---|
| non_software | agent_workflow | 30 |
| non_software | development | 19 |
| non_software | other | 15 |
| data_analysis | development | 11 |
| data_analysis | agent_workflow | 10 |
| non_software | code_quality | 7 |
| other | agent_workflow | 6 |
| development | agent_workflow | 5 |
| deployment | agent_workflow | 5 |
| deployment | development | 5 |

Categories humans often assign together (natural overlap):

- data_analysis + non_software: 8
- code_quality + development: 6
- code_quality + deployment: 5
- agent_workflow + documentation: 4
- development + security: 4
- agent_workflow + development: 4
- agent_workflow + non_software: 3
- deployment + development: 2

## 5. Ambiguous / multi-purpose skills (263 flagged)

| Skill | Human | AI | Keyword | Flags |
|---|---|---|---|---|
| Codebase Onboarding Engineer | other | development, documentation | agent_workflow, code_quality, deployment, development | ai_other_vs_human, both_wrong, classifiers_disagree, keyword_broad, keyword_other_vs_human |
| ai-writing-assistants | code_quality, debugging, development | documentation, non_software | agent_workflow, code_quality, development, documentation | both_wrong, classifiers_disagree, keyword_broad, multi_label |
| bv | code_quality, data_analysis | data_analysis, development | agent_workflow, code_quality, deployment, development, documentation, non_software | both_wrong, classifiers_disagree, keyword_broad, multi_label |
| ci-triage | debugging, deployment | agent_workflow, testing | agent_workflow, development, documentation, testing | both_wrong, classifiers_disagree, keyword_broad, multi_label |
| clarifai-pipelines | deployment, development | data_analysis, deployment | agent_workflow, data_analysis, development, documentation | both_wrong, classifiers_disagree, keyword_broad, multi_label |
| data-report | data_analysis, development | data_analysis, non_software | other | both_wrong, classifiers_disagree, keyword_other_vs_human, multi_label |
| database-migration | deployment, development | deployment, documentation | code_quality, deployment, development, testing | both_wrong, classifiers_disagree, keyword_broad, multi_label |
| doc-brd-fixer | agent_workflow, documentation | code_quality, documentation | agent_workflow, development, documentation | both_wrong, classifiers_disagree, keyword_broad, multi_label |
| dynamic | development, security | development, documentation | agent_workflow, deployment, development, documentation, security | both_wrong, classifiers_disagree, keyword_broad, multi_label |
| egx-monitor | debugging, non_software | agent_workflow, deployment | agent_workflow, debugging, deployment, development, security | both_wrong, classifiers_disagree, keyword_broad, multi_label |
| fablize | agent_workflow, documentation | agent_workflow, development | agent_workflow, deployment, development | both_wrong, classifiers_disagree, keyword_broad, multi_label |
| formal-lib | other | development, documentation | agent_workflow | ai_other_vs_human, both_wrong, classifiers_disagree, keyword_other_vs_human |
| gog-slides | other | development, non_software | agent_workflow | ai_other_vs_human, both_wrong, classifiers_disagree, keyword_other_vs_human |
| guard | other | agent_workflow, security | agent_workflow | ai_other_vs_human, both_wrong, classifiers_disagree, keyword_other_vs_human |
| hypermedia-link-generator | other | development | agent_workflow, development | ai_other_vs_human, both_wrong, classifiers_disagree, keyword_other_vs_human |
| internal-devops-core-principles | code_quality, deployment | agent_workflow, deployment | agent_workflow, code_quality, deployment, development, security, testing | both_wrong, classifiers_disagree, keyword_broad, multi_label |
| nitro-usage | other | development, documentation | development, testing | ai_other_vs_human, both_wrong, classifiers_disagree, keyword_other_vs_human |
| pre-publish-review | code_quality, deployment | development, documentation | development, documentation, testing | both_wrong, classifiers_disagree, keyword_broad, multi_label |
| protein_solubility_optimization | data_analysis, non_software | development, non_software | agent_workflow, code_quality, development, testing | both_wrong, classifiers_disagree, keyword_broad, multi_label |
| python-doctor | code_quality, security | code_quality, security, testing | agent_workflow, code_quality, deployment, development, documentation, security, testing | both_wrong, classifiers_disagree, keyword_broad, multi_label |

## 6. Error patterns and suggested improvements

- **ai**: predicts 1.80 labels/skill (humans 1.19); over-predicts on 165 skills, under-predicts on 3; 155 partially correct, 50 completely wrong; said 'other' wrongly 0x, missed 'other' 10x.
- **keyword**: predicts 2.88 labels/skill (humans 1.19); over-predicts on 172 skills, under-predicts on 8; 146 partially correct, 95 completely wrong; said 'other' wrongly 24x, missed 'other' 7x.

- ai: over-predicts 'testing' (16 false positives vs 8 true skills); tighten its criteria in the prompt.
- ai: misses 4/6 human 'debugging' skills (low recall); review its definition and prompt examples.
- ai: over-predicts 'documentation' (48 false positives vs 23 true skills); tighten its criteria in the prompt.
- ai: over-predicts 'development' (64 false positives vs 57 true skills); tighten its criteria in the prompt.
- ai: misses 10/10 human 'other' skills (low recall); review its definition and prompt examples.
- keyword: over-predicts 'testing' (56 false positives vs 8 true skills); tighten its criteria or raise the match threshold.
- keyword: over-predicts 'debugging' (30 false positives vs 6 true skills); tighten its criteria or raise the match threshold.
- keyword: over-predicts 'documentation' (45 false positives vs 23 true skills); tighten its criteria or raise the match threshold.
- keyword: over-predicts 'deployment' (45 false positives vs 22 true skills); tighten its criteria or raise the match threshold.
- keyword: over-predicts 'code_quality' (42 false positives vs 32 true skills); tighten its criteria or raise the match threshold.
- keyword: over-predicts 'security' (54 false positives vs 18 true skills); tighten its criteria or raise the match threshold.
- keyword: misses 13/21 human 'data_analysis' skills (low recall); review its definition and add keywords.
- keyword: over-predicts 'development' (118 false positives vs 57 true skills); tighten its criteria or raise the match threshold.
- keyword: over-predicts 'agent_workflow' (135 false positives vs 51 true skills); tighten its criteria or raise the match threshold.
- keyword: misses 56/72 human 'non_software' skills (low recall); review its definition and add keywords.
- keyword: misses 7/10 human 'other' skills (low recall); review its definition and add keywords.
- keyword: over-predicts 'other' (24 false positives vs 10 true skills); tighten its criteria or raise the match threshold.
- ai: predicts 1.80 labels/skill vs 1.19 from humans; it is over-labelling multi-purpose skills.
- keyword: predicts 2.88 labels/skill vs 1.19 from humans; it is over-labelling multi-purpose skills.
- keyword: 'skill' (agent_workflow) caused 108 false positives vs 40 correct hits; remove it or require a second match.
- keyword: 'workflow' (agent_workflow) caused 73 false positives vs 23 correct hits; remove it or require a second match.
- keyword: 'api' (development) caused 60 false positives vs 19 correct hits; remove it or require a second match.
- keyword: 'test' (testing) caused 52 false positives vs 8 correct hits; remove it or require a second match.
- keyword: 'skills' (agent_workflow) caused 49 false positives vs 23 correct hits; remove it or require a second match.
- ai: 'agent_workflow' is often mistaken for 'development' (7x); clarify the boundary between them in the guidelines/prompt.
- ai: 'code_quality' is often mistaken for 'documentation' (6x); clarify the boundary between them in the guidelines/prompt.
- ai: 'non_software' is often mistaken for 'agent_workflow' (6x); clarify the boundary between them in the guidelines/prompt.
- keyword: 'non_software' is often mistaken for 'agent_workflow' (30x); clarify the boundary between them in the guidelines/prompt.
- keyword: 'non_software' is often mistaken for 'development' (19x); clarify the boundary between them in the guidelines/prompt.
- keyword: 'non_software' is often mistaken for 'other' (15x); clarify the boundary between them in the guidelines/prompt.
