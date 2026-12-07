---
license: cc-by-nc-sa-4.0
language:
- en
task_categories:
- text-classification
pretty_name: "ConvoSense: Customer Tone on AmazonHelp"
size_categories:
- n<1K
tags:
- customer-support
- tone
- twitter
configs:
- config_name: default
  data_files:
  - split: train
    path: train.csv
  - split: validation
    path: validation.csv
  - split: test
    path: test.csv
---

# Dataset card: ConvoSense customer tone

## Dataset summary

ConvoSense contains 506 customer-support conversations between customers and Amazon's support account
(AmazonHelp) on Twitter in late 2017. Each conversation is labeled with the **tone of the customer's last
message**, one of five classes:

| Label | Tone | Short meaning |
| ---: | --- | --- |
| 1 | Appreciative or positive | Gratitude, satisfaction or praise |
| 2 | Neutral or informational | States facts or answers a question, no visible emotion |
| 3 | Help-seeking or asking a question | Calmly asks a question or for help |
| 4 | Frustrated or complaining | Unhappy or critical, without demands or threats |
| 5 | Escalatory or requesting immediate resolution | Demands, threats, accusations or clearly rising anger |

The labels were collected by ARI 410/510 Team 9 (University of Michigan-Flint, Fall 2026) and used for a
class Kaggle competition. Now that the competition is over, all three splits are released with labels.

**Content warning.** The conversations are real public tweets. Some contain profanity, insults and angry
complaints, and a few contain personal details that customers wrote themselves.

## Supported task

Single-label, five-class text classification. The input is the customer's last message, with the earlier
conversation as context. The official metric is **macro F1** (every tone counts equally, because the
classes are imbalanced: always guessing "Frustrated" gets 43% accuracy but only 0.12 macro F1).

## Data fields

| Field | Type | Meaning |
| --- | --- | --- |
| `id` | string | `tweet_id` of the first tweet in the thread (from the source dataset) |
| `conversation` | string | Every turn in time order, separated by ` \| `. Each turn is `[customer] - text` or `[agent] - text` |
| `last_customer_message` | string | The customer's last turn (or last run of consecutive customer turns). The label describes this text |
| `label` | int | Tone number, 1 to 5 (see the table above) |
| `tone` | string | Tone name for `label` |
| `leaderboard` | string | For test conversations, the Kaggle half they were scored in: `public` or `private`. `none` for train and validation |

Preprocessing applied to the text: `@mentions` removed, links replaced by `[link]` and images by `[image]`,
agent sign-offs such as `^AJ` removed, HTML entities decoded, and Spanish turns machine-translated to English.

## Splits and label distribution

| Tone | Train | Validation | Test (public / private) | All |
| --- | ---: | ---: | ---: | ---: |
| Appreciative | 34 | 12 | 11 (6 / 5) | 57 |
| Neutral | 48 | 17 | 16 (8 / 8) | 81 |
| Help-seeking | 56 | 19 | 19 (9 / 10) | 94 |
| Frustrated | 130 | 44 | 43 (21 / 22) | 217 |
| Escalatory | 34 | 11 | 12 (6 / 6) | 57 |
| **Total** | **302** | **103** | **101 (50 / 51)** | **506** |

The split is about 60 / 20 / 20, stratified by tone (scikit-learn, seed 42), and frozen in
`competition/split_assignments.csv`. The test set was split again in half, stratified, into the Kaggle public
and private leaderboards. A chi-square test rejects equal class sizes (p < 0.001), so Frustrated is about
four times as common as the smallest tones.

## Dataset creation

### Source data

The conversations come from the Kaggle dataset
[Customer Support on Twitter](https://www.kaggle.com/datasets/thoughtvector/customer-support-on-twitter)
(`thoughtvector`, CC BY-NC-SA 4.0): about 2.8 million tweets between customers and 108 brands' support
accounts, almost all from October to December 2017. We did not collect any tweets ourselves.

### Building conversations

The pipeline in `src/pipeline/` (documented step by step in the repository README):

1. **Group** tweets into threads with the reply links (`response_tweet_id`, `in_response_to_tweet_id`).
2. **Sequence** each thread into `[customer]` / `[agent]` turns, clean the text, and record the last customer message.
3. **Language filter**: detect each message's language with fastText (`lid.176`); keep English, translate
   Spanish with Argos Translate, drop conversations with any other language.
4. **Keep multi-turn** conversations, where the customer and the agent each speak at least twice, so the
   tone develops over a real exchange.
5. Keep **one brand, AmazonHelp**: 25,421 conversations remain, from which the annotation batches were drawn.

### Annotation process

- **Tool**: [Potato](https://github.com/davidjurgens/potato), run locally by each annotator.
- **Annotators**: seven ARI 410/510 students, each working independently with the same guidelines.
- **Guidelines**: `Customer Tone Annotation Guidelines.md` in the repository. They define each tone with real
  examples, list signals and traps (for example, sarcastic thanks are a complaint, and a bare "thanks" is
  Neutral), and give an order of precedence for mixed messages: Escalatory, then Frustrated, then
  Help-seeking, then Appreciative, then Neutral.
- **Assignment**: each annotator got a batch of 100 conversations: 30 shared with every annotator (to measure
  agreement) and 70 of their own. Annotator 5 returned 82 of 100. In total, 682 labels on 506 conversations.
- The 30 shared conversations were picked by a rule-based estimate of tone to be fairly clear-cut and to cover
  all five tones evenly, so agreement on them may be higher than on the rest.

### Agreement

Measured on the 30 shared conversations:

| Metric | Score |
| --- | ---: |
| Krippendorff's alpha (main metric; handles missing labels) | 0.433 |
| Fleiss' kappa (26 conversations labeled by all seven) | 0.443 |
| Mean pairwise Cohen's kappa (21 pairs) | 0.437 |
| Mean pairwise percentage agreement | 0.572 |

This is moderate agreement (Landis and Koch). Pairwise kappa ranged from 0.26 to 0.75. 27 of the 30 shared
conversations had at least one disagreement. The most common disagreements were Frustrated vs. Escalatory,
then Appreciative vs. Help-seeking, then Frustrated vs. Help-seeking and Frustrated vs. Neutral.

### Ground-truth labels

- **476 conversations** were labeled by one annotator; that label is the ground truth.
- **30 shared conversations** were decided by a **reliability-weighted vote**: each annotator's weight is
  their mean Cohen's kappa with the other annotators (0.34 to 0.48), and the tone with the largest total
  weight wins. A plain majority vote left two 3–3 ties; the weighted vote breaks every tie.
- Code: `src/annotation_analysis/determine_ground_truth.py`; method write-up: `docs/ground_truth_method.md`.

## Competition results

Eleven classmates entered our Kaggle competition ("Customer Support Tone Classification", macro F1) and
submitted 21 runs. The table lists every run, together with our own baselines and models (in italics),
ordered by macro F1 on the **full test set** (101 conversations). The last two columns are the public half
(50 conversations) and the private half (51) that Kaggle showed.

| Participant | Run | Approach | Full test (101) | Public (50) | Private (51) |
| --- | --- | --- | ---: | ---: | ---: |
| *Team 9 (host)* | *llm-claude* | *Phase 3 LLM baseline: Claude Opus 5.5 zero-shot with our guideline prompt, through the API* | *0.541* | *0.541* | *0.530* |
| Khurram Shafique | run3 | Twitter-RoBERTa sentiment model, fine-tuned end to end | 0.464 | 0.475 | 0.454 |
| Elijah Zinsli | run3 | RoBERTa-large fine-tuned, with context, refit on train + validation | 0.462 | 0.462 | 0.456 |
| *Team 9 (host)* | *final-model* | *Our final model: Twitter-RoBERTa sentiment model fine-tuned on train + validation (the model in the app)* | *0.461* | *0.443* | *0.472* |
| Khurram Shafique | run4 | Mean of the class probabilities of run1, run2 and run3 | 0.454 | 0.391 | 0.508 |
| Khurram Shafique | run2 | MPNet embeddings (last message + conversation), MLP | 0.448 | 0.404 | 0.484 |
| *Team 9 (host)* | *llm-gpt5* | *Phase 2a LLM baseline: GPT-5 zero-shot, pasted into ChatGPT, 50 of the 101 test conversations* | *0.447 (on 50)* |  |  |
| Ian Slackta | run2 | MPNet embeddings (last message + conversation), MLP | 0.429 | 0.409 | 0.454 |
| *Team 9 (host)* | *tfidf-lr* | *Baseline: TF-IDF + logistic regression (on Kaggle as Group 9_logistic_regression)* | *0.428* | *0.398* | *0.463* |
| Aseel Salameh | run3 | Frozen Twitter-RoBERTa features + logistic regression | 0.427 | 0.436 | 0.411 |
| William Elder | run1 | TF-IDF + logistic regression, with context | 0.412 | 0.351 | 0.488 |
| Cross Pui | run3 | MiniLM embeddings + MLP, last message only | 0.388 | 0.366 | 0.408 |
| Aseel Salameh | run2 | Frozen Twitter-RoBERTa features + small neural network | 0.384 | 0.299 | 0.454 |
| Rafat Saeed | run5 | Character TF-IDF + balanced logistic regression, with conversation context | 0.381 | 0.395 | 0.365 |
| Elijah Zinsli | run2 | BERT-base fine-tuned, with context, 6 epochs | 0.366 | 0.329 | 0.396 |
| Daud Jan | run1 | TF-IDF (words and word pairs) + logistic regression on the full conversation | 0.364 | 0.318 | 0.411 |
| Ian Slackta | run1 | Character TF-IDF on last message and conversation, logistic regression | 0.359 | 0.375 | 0.342 |
| Elijah Zinsli | run1 | BERT-base fine-tuned, with context, 4 epochs | 0.358 | 0.388 | 0.323 |
| Jaqueline Marroquin | run1 | BERT features + balanced logistic regression | 0.357 | 0.273 | 0.428 |
| Aseel Salameh | run1 | TF-IDF word and character counts + logistic regression | 0.351 | 0.312 | 0.384 |
| Khurram Shafique | run1 | TF-IDF word + character n-grams with conversation context, logistic regression | 0.311 | 0.288 | 0.331 |
| Luke Stemmerich | run1 | TF-IDF + regularized logistic regression | 0.287 | 0.272 | 0.296 |
| Bradley Moore | CST-T2 | BERT features + neural network (256, 64) | 0.223 | 0.248 | 0.181 |
| *Team 9 (host)* | *random* | *Baseline: uniform random guess, seed 3 (on Kaggle as Group 9_dummy_baseline)* | *0.208* | *0.266* | *0.148* |
| Bradley Moore | CST-T | BERT features + neural network (128, 32) | 0.205 | 0.223 | 0.185 |
| Bradley Moore | CST-T3 | BERT features + neural network (384, 96) | 0.193 | 0.214 | 0.173 |
| *Team 9 (host)* | *majority* | *Baseline: always predicts Frustrated or complaining* | *0.119* | *0.118* | *0.121* |

- Every row is scored from the run's prediction file and the answer key with
  `src/phase3/score_submissions.py`. For every Kaggle submission, the public and private scores equal the
  ones Kaggle computed. Run names and descriptions are from each participant's write-up.
- The Phase 2a LLM baseline was run on 50 test conversations only.

The ranking depends strongly on the half: the same run moves by 0.07 macro F1 on average between the public
and the private half, and by up to 0.16. Each half has only 5 or 6 examples of the rarest tones.

**Hardest conversations.** 61 of the 101 test conversations were missed by at least half of the 21
participant runs, and 8 by every run. Neutral conversations were missed most often (by 86% of runs on
average), then Escalatory (73%), Help-seeking (61%), Frustrated (47%) and Appreciative (35%).

## Considerations for using the data

- **Small and single-annotated.** Most items have one label from one student (90 of the 101 test
  conversations), and agreement on the shared items was only moderate, so some labels are debatable. The
  21 competition runs were wrong on 59% of the single-annotator test conversations and on 46% of the 11 that
  were decided by a vote, and all 8 conversations that every run missed have a single annotator. Treat test scores within about ±0.05 macro F1 as ties; a 95% bootstrap interval for one
  model's test macro F1 is about ±0.09.
- **One brand, one platform, one period.** Only AmazonHelp, only Twitter, only late 2017, English (plus
  machine-translated Spanish). Tone cues may differ for other companies, channels, or languages.
- **Lost context.** Links, images and @mentions were removed, and tweets were limited to 280 characters, so
  some messages refer to things the reader cannot see.
- **Personal information.** Author ids were removed, but the text may still contain names, order numbers or
  other details that customers posted publicly. Do not try to identify people.
- **Not for decisions about individuals.** The labels describe the tone of text, not a person's emotional state.

## License and citation

The source tweets come from the Customer Support on Twitter dataset, licensed CC BY-NC-SA 4.0, and Twitter's
terms apply to the tweet text. Because of the ShareAlike term, the processed conversations and our labels are
also released under **CC BY-NC-SA 4.0** (non-commercial use only, with attribution). The code in the
repository is MIT-licensed.

Created by ARI 410/510 Team 9 (Venkat Repaka, Vishnu, Roshkrishna Ranjith), University of Michigan-Flint, 2026.
