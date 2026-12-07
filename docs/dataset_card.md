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

Eleven classmates entered our Kaggle competition
("ConvoSense: Customer Tone on AmazonHelp", macro F1). The table shows each participant's best run with the
public-leaderboard score they reported in their Phase 2b form (the public leaderboard is 50 of the 101 test
conversations).

| Participant | Best run | Approach | Public macro F1 |
| --- | --- | --- | ---: |
| Khurram Shafique | run3 | Twitter-RoBERTa sentiment model, fine-tuned end to end | 0.475 |
| Elijah Zinsli | run3 | RoBERTa-large, fine-tuned, refit on train + validation | 0.462 |
| Aseel Salameh | run3 | Frozen Twitter-RoBERTa features + logistic regression | 0.436 |
| Ian Slackta | run2 | MPNet embeddings (last message + conversation) + MLP | 0.409 |
| *Team 9 baseline* | | *TF-IDF + logistic regression* | *0.398* |
| Rafat Saeed | run5 | Character TF-IDF + logistic regression, with conversation context | 0.395 |
| Cross Pui | run3 | MiniLM embeddings + MLP, last message only | 0.366 |
| William Elder | run1 | TF-IDF + logistic regression, with context | 0.351 |
| Daud Jan | run1 | TF-IDF + logistic regression on the full conversation | 0.318 |
| Jaqueline Marroquin | run1 | BERT features + balanced logistic regression | 0.273 |
| Luke Stemmerich | run1 | TF-IDF + regularized logistic regression | 0.272 |
| *Team 9 baseline* | | *Random guess (seed 3)* | *0.266* |
| Bradley Moore | CST-T2 | BERT features + neural network | 0.247* |
| *Team 9 baseline* | | *Always "Frustrated"* | *0.118* |

\* As reported in his form, which does not say whether this is the validation or the public score.

## Considerations for using the data

- **Small and single-annotated.** Most items have one label from one student, and agreement on the shared
  items was only moderate, so some labels are debatable. Treat test scores within about ±0.05 macro F1 as ties.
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
