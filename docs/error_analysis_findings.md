# Classification Error Analysis Findings

## What we compared

We compared the AI and keyword classifiers against the same 270 evaluation reference labels. Both classifiers returned predictions for every skill. The detailed results are saved in `results/error_analysis_final/`.

## Main errors

The AI classifier produced 242 false-positive category assignments and 77 false negatives. The keyword baseline produced 579 false positives and 122 false negatives.

Both classifiers tended to add extra labels. AI assigned an average of 1.80 labels per skill, compared with 2.88 for keywords and 1.19 in the reference labels. This helps explain why many predictions were partly correct but did not match the full reference label set.

## Where each classifier did better

We used Jaccard similarity to compare how closely each prediction matched the reference labels. AI scored higher on 165 skills, while keywords scored higher on 41. Both classifiers matched the reference labels exactly on 8 skills. They received the same score without an exact match on another 56.

Two examples show where AI handled the context better:

- **mfe-waves:** AI matched `non_software`. The keyword classifier predicted `development` because it found “angular” and “spring,” even though the skill discusses physics.
- **interview-coach:** AI matched `non_software`. Keywords predicted `agent_workflow` after finding the generic words “skill” and “workflow.”

The keyword classifier also had cases where it matched the reference labels more closely:

- **example-skill:** Keywords matched `agent_workflow`. AI predicted `development` and `documentation`, missing that the example teaches how to structure an agent skill.
- **orca-benchmark:** Keywords matched `agent_workflow`. AI added `testing`, which was not included in the reference label.

## Categories that were often confused

The keyword baseline frequently assigned software categories to skills labeled `non_software`. On 30 skills, it missed `non_software` while predicting `agent_workflow`. The same pattern occurred with `development` on 19 skills.

For AI, recurring disagreements included missing `agent_workflow` while predicting `development` on 7 skills, and missing `code_quality` while predicting `documentation` on 6.

These counts track pairs of missed and extra labels within a skill. They do not establish that the classifier directly substituted one category for another.

## Multi-purpose skills and unclear boundaries

The reference labels assign multiple categories to 48 skills. The report flags 263 skills for review, but that number includes ordinary prediction disagreements. It should not be interpreted as 263 confirmed ambiguous skills.

For example, **python-doctor** covers code auditing, security checks, and optional test execution. Its reference labels are `code_quality;security`, while AI also predicted `testing`. This case shows how the boundary between a main purpose and a supporting activity can affect the result.

## Possible improvements

Generic keywords account for many extra labels. The word “skill” contributed to 108 false-positive `agent_workflow` assignments and 40 correct assignments. “Workflow” contributed to 73 false positives and 23 correct assignments.

For future versions, we could:

- Require more context before assigning categories from generic keywords.
- Distinguish framework names from ordinary words, such as “Spring” and a physical spring.
- Give the AI clearer examples of main purposes versus supporting activities.
- Clarify the boundaries between agent orchestration, development, and documentation.

These changes should be tested on development examples and a separate future evaluation set. We should preserve the current predictions and scores as the completed experiment.

## Limitations

The scores measure agreement with the saved reference labels. Some categories have few examples, so individual disagreements can noticeably affect their results.

Also, 119 AI inputs were shortened to fit the configured input limit. This may have removed useful context, although the current analysis does not show whether it caused specific errors.