# Roshkrishna's AI log (Phase 3)

ARI 410/510 · Team 9 · ConvoSense · Project Phase 3: From Leaderboard to Usable System

This log covers **only my part** of Phase 3 (Roshkrishna Ranjith). It does not describe how my teammates
used AI. Venkat Repaka can copy from it into the team statement, `AI_LOG.md`.

**Tool:** Claude Code, Anthropic's coding assistant, in the Claude desktop app. I used it throughout my
part of this phase.

**Not covered by this log:** Claude Opus 5.5 called through the Anthropic API is one of the four approaches
we compared ([src/phase3/llm_baseline_claude.py](src/phase3/llm_baseline_claude.py), zero-shot, with the
team's labeling prompt). That is part of the system we evaluated, not help with the work. It is described in
the [README](README.md) and the [model card](docs/model_card.md).

## Structured statement

| Phase | Used AI? | How (mode + what I asked) | How I checked, corrected or overrode it |
| --- | --- | --- | --- |
| Planning and understanding | Yes | **Information + Advice.** I gave it the Phase 3 handout and asked what had to be done and in what order. I also asked what the 5-minute demo has to cover. | I decided what to build and what to leave for later. I decided that my work goes to the `phase3` branch for Venkat to review and merge, never straight to `main`. The app was redeployed only when I said so. |
| Coding and debugging | Yes | **Creation.** It wrote and ran the Phase 3 scripts in [src/phase3/](src/phase3/): fine-tuning Twitter-RoBERTa, the comparison of the four candidates, the Claude baseline, the test-set predictions, scoring the participants' runs, the error analysis, and the upload to Hugging Face. It wrote the first single-page app in [app/](app/) and its Dockerfile, and it deployed the app to Google Cloud Run. In the redesigned app, which Venkat built, it only corrected facts and numbers in the text. | Every score in the tables is computed from saved prediction files, so it can be re-run. After each deploy the live link was opened and clicked through, and its answers were compared with the local model's. I did every login myself (Kaggle, Hugging Face, Google Cloud). Before pushing, the repository was checked for API keys and tokens; none are in it. |
| Analysis and interpretation | Yes | **Advice + Information.** It compared the four candidates on validation data and recommended the fine-tuned Twitter-RoBERTa. It scored all 21 participant runs on the full test set. It found the hardest test conversations and explained the "thanks" mistake by deleting one word at a time and asking the model again. | I chose the final model. Numbers that are said out loud or shown in the app were checked against the data files before use. Some did not match and were changed: for example, a line saying Neutral has only "a few dozen" examples was wrong (it has 81), and the difference from Khurram Shafique's run was first described incorrectly and then fixed. |
| Report writing, formatting, editing | Yes | **Creation.** It drafted the README user guide, the [dataset card](docs/dataset_card.md), the [model card](docs/model_card.md), the leaderboard table, my edits to the 5-minute talk script and its PDF, and this log. | I read the drafts. For the talk script I gave the outline for the introduction and the text of the limitations myself; it rewrote them in simpler English and checked the numbers. I decided what stays in the repository. |

## What I did not use AI for

- Logging in to any service, creating accounts, or approving anything on my behalf.
- Deciding which model to deploy, what to push, and when to deploy.

## Commits this log refers to

My Phase 3 commits are the ones by `LUCIFER5671` on the `phase3` branch, from "Add Phase 3: tone model,
Gradio app, and documentation drafts" (December 6) to "Talk script: shorter intro, why macro F1, and a
limitations section" (December 8).
