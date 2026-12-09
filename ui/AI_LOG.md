# Generative AI Use Statement

## Venkat Repaka

| Phase | Used AI? | How (mode + what was asked) | How it was checked / corrected / overridden |
|---|---|---|---|
| **Planning & understanding** | Yes | **Advice.** Gave it the project PDF and the first version of the app. Requested a way to walk the audience through a few examples, and a way to show why the model chose a label by running it several times with a few words left out each time (this became the "Why this label?" tab). Also requested an explanation of how the app was built and which model it uses, whether a classmate's submission could be fine-tuned further, and whether the Try it tab should show the true label.<br>**Information.** Near the end, requested a check of what the final submission must contain and what the app and the presentation should show. | Set the limits myself: keep Gradio; reuse the model code in `app/` and change nothing outside `ui/`. Claude suggested labelling 25,421 unlabeled conversations with the Claude API and training on them; I rejected it because we do not want API cost in the deployed app, so Claude appears only as a baseline marked "not deployed". Checked the submission list against the project PDF myself. |
| **Coding & debugging** | Yes | **Creation.** The design of the app is mine; the code is Claude's. I decided what the app shows, which tabs and elements it has, where they go and how they behave, and Claude wrote all of the UI code in `ui/app.py` to that design. The UI was built iteratively: I reviewed each version, asked for design changes, and Claude updated the code. It also wrote `ui/Dockerfile` and `Dockerfile.dockerignore`, bundled the train / validation / test files in `ui/dataset/`, saved the model's test-set answers so the Dataset tab opens instantly, and wrote `src/annotation_analysis/annotator_vs_consensus.py`, which scores each annotator against the consensus labels.<br>**Debugging.** Found that the Dataset tab was slow because it ran the model on 101 conversations (about 32 s on 2 CPUs), not because of a download. | I tested each version of the app myself, rejected the parts that were confusing or misleading, and reported the bugs I found until they were fixed. Claude also checked each change in the browser. The Docker image was run with networking switched off and gave the same predictions as the local app. |
| **Analysis & interpretation** | Yes | **Information.** Requested measurements of how often the model is right on the test set, by confidence level and by tone, and a check that the Kaggle files I downloaded match our competition upload. | Checked the demo examples against our annotation guidelines myself and corrected the talking points where they did not follow them. Numbers shown in the app and the scripts are read from our result files or recomputed from the model, not typed in by hand. |
| **Report writing, formatting, editing** | Yes | **Creation.** The demo script for the 5-minute presentation was written together: Claude drafted it from the app, I gave the outline and corrections, and Claude revised it until it matched what I wanted to say. Also requested updates to the README and the docs as the app changed, the user guide PDF (`docs/user_guide.pdf`), the limitations text, the class Discord post, and a draft of this statement. | I read every draft; the final decision on the content was mine. Claude re-ran the demo examples through the model so the script describes what the app actually shows. |

## Roshkrishna Ranjith

This log covers **only my part** of the work (Roshkrishna Ranjith). It does not describe how my teammates
used AI.

**Tool:** Claude Code, Anthropic's coding assistant, in the Claude desktop app. I used it throughout my
part of this phase.

**Not covered by this log:** Claude Opus 5.5 called through the Anthropic API is one of the four approaches
we compared ([src/phase3/llm_baseline_claude.py](../src/phase3/llm_baseline_claude.py), zero-shot, with the
team's labeling prompt). That is part of the system we evaluated, not help with the work. It is described in
the [README](../README.md) and the [model card](../docs/model_card.md).

### Structured statement

| Phase | Used AI? | How (mode + what I asked) | How I checked, corrected or overrode it |
| --- | --- | --- | --- |
| Planning and understanding | Yes | **Information + Advice.** I gave it the project handout and asked what had to be done and in what order. I also asked what the 5-minute demo has to cover. | I decided what to build and what to leave for later. I decided that my work goes to the `phase3` branch for Venkat to review and merge, never straight to `main`. The app was redeployed only when I said so. |
| Coding and debugging | Yes | **Creation.** It wrote and ran the scripts in [src/phase3/](../src/phase3/): fine-tuning Twitter-RoBERTa, the comparison of the four candidates, the Claude baseline, the test-set predictions, scoring the participants' runs, the error analysis, and the upload to Hugging Face. It wrote the first single-page app in [app/](../app/) and its Dockerfile, and it deployed the app to Google Cloud Run. In the redesigned app, which Venkat built, it only corrected facts and numbers in the text. | Every score in the tables is computed from saved prediction files, so it can be re-run. After each deploy the live link was opened and clicked through, and its answers were compared with the local model's. I did every login myself (Kaggle, Hugging Face, Google Cloud). Before pushing, the repository was checked for API keys and tokens; none are in it. |
| Analysis and interpretation | Yes | **Advice + Information.** It compared the four candidates on validation data and recommended the fine-tuned Twitter-RoBERTa. It scored all 21 participant runs on the full test set. It found the hardest test conversations and explained the "thanks" mistake by deleting one word at a time and asking the model again. | I chose the final model. Numbers that are said out loud or shown in the app were checked against the data files before use. Some did not match and were changed: for example, a line saying Neutral has only "a few dozen" examples was wrong (it has 81), and the difference from Khurram Shafique's run was first described incorrectly and then fixed. |
| Report writing, formatting, editing | Yes | **Creation.** It drafted the README user guide, the [dataset card](../docs/dataset_card.md), the [model card](../docs/model_card.md), the leaderboard table, my edits to the 5-minute talk script and its PDF, and this log. | I read the drafts. For the talk script I gave the outline for the introduction and the text of the limitations myself; it rewrote them in simpler English and checked the numbers. I decided what stays in the repository. |

### What I did not use AI for

- Logging in to any service, creating accounts, or approving anything on my behalf.
- Deciding which model to deploy, what to push, and when to deploy.

### Commits this log refers to

My commits are the ones by `LUCIFER5671` on the `phase3` branch, from December 6 to December 8.
