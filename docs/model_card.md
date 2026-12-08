---
license: cc-by-nc-sa-4.0
language:
- en
library_name: transformers
pipeline_tag: text-classification
base_model: cardiffnlp/twitter-roberta-base-sentiment-latest
datasets:
- Lucifix/convosense-customer-tone
metrics:
- f1
tags:
- customer-support
- tone
- twitter
---

# Model card: ConvoSense tone classifier (Twitter-RoBERTa, fine-tuned)

## Model summary

This model reads a customer-support conversation from Twitter and predicts the **tone of the customer's last
message**: Appreciative or positive, Neutral or informational, Help-seeking or asking a question, Frustrated
or complaining, or Escalatory or requesting immediate resolution. It returns a probability for each tone.

It is [`cardiffnlp/twitter-roberta-base-sentiment-latest`](https://huggingface.co/cardiffnlp/twitter-roberta-base-sentiment-latest)
(RoBERTa-base, 125M parameters, pretrained on about 124M tweets and tuned for sentiment) with a new five-way
classification head, fine-tuned end to end on the [ConvoSense dataset](https://huggingface.co/datasets/Lucifix/convosense-customer-tone).

- **Developed by:** ARI 410/510 Team 9, University of Michigan-Flint (Fall 2026)
- **Approach credit:** fine-tuning this particular Twitter sentiment model end to end was the best
  participant run in our Kaggle competition (0.464 macro F1 on the full test set), by **Khurram Shafique**
  (Phase 2b run3). **Aseel Salameh** also showed
  that this model's tweet-trained representations beat general-purpose sentence encoders on our data. We
  retrained it ourselves with our own code; see "Training" for what we changed.
- **Code:** https://github.com/VenkatRepaka/CONVOSENSE (branch `phase3`, `src/phase3/train_tone_model.py`)
- **Live demo:** https://convosense-tone-404093821594.us-central1.run.app

## Intended use

- **Intended:** analysing the tone of customer messages in English customer-support chats or social-media
  threads, for example to sort a queue so escalating customers are seen first, or to study how tone changes
  during a conversation. Best used as a helper for a human, with the confidence shown.
- **Out of scope:** judging a person's emotions or mental state; automated decisions about a customer
  (refunds, bans) without human review; other languages; long emails or documents; the agent's tone.

## How to use

```python
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

model_id = "Lucifix/convosense-tone-roberta"
tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForSequenceClassification.from_pretrained(model_id).eval()

last_message = "Still no refund after two weeks. This is ridiculous."
context = "[customer] - Where is my refund? | [agent] - It can take 5-7 business days."
tokenizer.truncation_side = "left"
inputs = tokenizer(last_message, context, truncation="longest_first", max_length=256, return_tensors="pt")
with torch.no_grad():
    probs = torch.softmax(model(**inputs).logits, dim=-1)[0]
print({model.config.id2label[i]: round(float(p), 3) for i, p in enumerate(probs)})
```

The input is a text pair: first the customer's last message (without the `[customer] - ` prefix), then the
earlier conversation (up to its last 1,000 characters). The context can be an empty string.
`app/convosense_tone.py` in the repository does exactly this formatting.

## Training

- **Data:** the 405 labeled ConvoSense conversations (train 302 + validation 103). The 101 test conversations
  were not used for training or for choosing settings.
- **Input:** a text pair, (customer's last message, earlier conversation), up to 256 tokens. When it is too
  long, the oldest part of the context is cut first.
- **Settings:** AdamW, learning rate 3e-5, weight decay 0.01, batch size 16, linear schedule with 10% warm-up,
  gradient clipping at 1.0, cross-entropy with balanced class weights (the rare tones count more), seed 42.
- **Choosing the number of epochs:** we trained on the 302 training conversations for 6 epochs and scored
  the 103 validation conversations after each one. Validation macro F1 was 0.407, 0.320, 0.481, **0.503**,
  0.478, 0.456, so epoch 4 was best and later epochs overfit. The final model was then retrained from the base
  model on all 405 conversations for 4 epochs.
- **Compared with Khurram Shafique's run:** the recipe is his: the same base model, the same input (the last
  message paired with the earlier conversation, cut from the left), learning rate 3e-5, batch size 16, warm-up
  with linear decay, a class-weighted loss and seed 42. What differs is small: our input limit is 256 tokens
  where his was 192, we kept 4 epochs where he kept 3 (each chosen on validation from a 6-epoch run), and our
  final model is retrained on train + validation. On the test set the two models score the same within noise
  (0.461 and 0.464 macro F1).
- **Hardware and time:** CPU only (16 threads); about 15 minutes for the final training run.
- **Code:** `src/phase3/train_tone_model.py --mode select --epochs 6`, then `--mode final --epochs 4`.

## Evaluation

Metric: **macro F1** over the five tones, the competition metric (accuracy is misleading because 43% of
conversations are Frustrated).

Validation: 103 conversations, every model trained on the 302 training conversations only. This is the
comparison the model was chosen on. Test: 101 conversations, trained models refit on train + validation
(for this model, that is the published checkpoint). The test labels were not seen until after the choice.

| Approach | Validation macro F1 | Validation accuracy | Test macro F1 | Test accuracy | Seconds per prediction (CPU) | Paid API |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| **This model** (fine-tuned Twitter-RoBERTa) | **0.503** | 0.524 | 0.461 | 0.446 | 0.09 | No |
| Claude Opus 5.5, zero-shot, team prompt | 0.472 | 0.495 | **0.541** | 0.554 | 2.34 | Yes |
| TF-IDF + logistic regression (team baseline, re-run) | 0.358 | 0.485 | 0.402 | 0.455 | 0.002 | No |
| Frozen Twitter-RoBERTa features + logistic regression | 0.345 | 0.388 | 0.400 | 0.406 | 0.04 | No |
| Always "Frustrated" | 0.120 | 0.427 | 0.119 | 0.426 | - | No |

**On the test set the zero-shot LLM is ahead of this model.** The test set is small (a 95% bootstrap interval
for the difference is -0.03 to +0.19 macro F1), but the LLM is probably the more accurate of the two. This
model's advantages are practical: no API key, no cost per message, no customer text sent to a third party,
and about 25 times faster.

Test results per tone for this model (public half 0.443, private half 0.472 macro F1):

| Tone | Test conversations | Correct | F1 |
| --- | ---: | ---: | ---: |
| Appreciative or positive | 11 | 11 | 0.79 |
| Neutral or informational | 16 | 3 | 0.21 |
| Help-seeking or asking a question | 19 | 11 | 0.54 |
| Frustrated or complaining | 43 | 11 | 0.37 |
| Escalatory or requesting immediate resolution | 12 | 9 | 0.41 |

Confidence on the test set: predictions above 80% were right 10 times out of 13, predictions between 50% and
65% 16 times out of 34, and predictions below 50% 19 times out of 53.

Scores for every run submitted to the competition are in the leaderboard in the project README.

## Limitations and risks

- **Moderate accuracy.** A little under half of predictions are right (45% on the test set), and macro F1 is
  0.46. Human annotators agreed only moderately (Krippendorff's alpha 0.43), so the labels themselves are noisy.
- **It over-calls Escalatory.** 19 of the 43 Frustrated test conversations were labeled Escalatory.
- **Neighbouring tones get mixed up**, the same pairs annotators disagreed on: Frustrated vs. Escalatory,
  Neutral vs. Help-seeking, and Neutral vs. Frustrated. Neutral is the hardest tone.
- **Low confidence is common.** Half of the test predictions have less than 50% confidence; treat those as a
  guess between the top two tones.
- **Narrow training data:** 405 conversations, one brand (AmazonHelp), Twitter, late 2017, English. Other
  companies, channels, slang from later years, or other languages may work worse.
- **Sarcasm and very short replies** ("ok", "thanks") depend on context; without the earlier conversation the
  model can read them literally.
- **Risks:** the output describes the tone of text, not a person's feelings. Do not use it alone to make
  decisions about customers, and do not use it to monitor individuals.

## License

The training data is CC BY-NC-SA 4.0 (derived from the Customer Support on Twitter dataset), so this model is
released under CC BY-NC-SA 4.0 as well: non-commercial use, with attribution. The base model is
CC BY 4.0 (Cardiff NLP, Loureiro et al., 2022, "TimeLMs: Diachronic Language Models from Twitter").
