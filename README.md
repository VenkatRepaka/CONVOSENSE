# ConvoSense: customer tone in support conversations

ConvoSense reads a customer-support conversation and tells you **how the customer sounds in their last
message**: appreciative, neutral, help-seeking, frustrated, or escalatory.

ARI 410/510 project, Team 9 (Venkat Repaka, Vishnu, Roshkrishna Ranjith), University of Michigan-Flint, Fall 2026.

## Everything in one place

| What | Where |
| --- | --- |
| **Try the system** (web app and API) | https://convosense-tone-404093821594.us-central1.run.app |
| **Model** and model card | https://huggingface.co/Lucifix/convosense-tone-roberta ([card in this repo](docs/model_card.md)) |
| **Dataset** and dataset card | [docs/dataset_card.md](docs/dataset_card.md); data files in [competition/participant/](competition/participant/) |
| **Annotation guidelines** | [Customer Tone Annotation Guidelines.md](Customer%20Tone%20Annotation%20Guidelines.md) |
| **Code** | this repository: [app/](app/) (the system), [src/phase3/](src/phase3/) (model and evaluation), [src/](src/) (data, annotation analysis, baselines) |
| **How the data was built** | [docs/data_pipeline.md](docs/data_pipeline.md), [docs/ground_truth_method.md](docs/ground_truth_method.md) |

**Content warning:** the conversations are real public tweets to Amazon's support account. Some contain
profanity and angry language.

---

## 1. Introduction

When a customer writes to a company's support account, *what* they ask is only half of the message. *How*
they say it matters too: a calm question, a complaint, and a threat to cancel all need different handling. A
support team that could see tone at a glance could answer escalating customers first and notice when a
conversation is going badly.

ConvoSense does this for one message at a time. You give it the customer's last message, and optionally the
conversation that came before it. It answers with one of five tones and a confidence for each:

| Tone | The customer... | Example |
| --- | --- | --- |
| Appreciative or positive | is pleased, grateful or praising | "Thank you!! You guys are the best" |
| Neutral or informational | states facts or answers a question, no visible emotion | "No, I have filed a claim directly." |
| Help-seeking or asking a question | calmly asks for information or help | "How do I change the delivery address?" |
| Frustrated or complaining | is unhappy or critical, without demands or threats | "Third time it's 'out for delivery'. Still waiting." |
| Escalatory or requesting immediate resolution | demands action, threatens or accuses | "I want a manager NOW or I'm cancelling Prime." |

Under the hood it is a language model that was pretrained on tweets and then fine-tuned by us on 405
conversations between customers and Amazon's support account on Twitter, labeled by seven student
annotators using our own guidelines. We built the whole pipeline in this course: defining the task, collecting
and cleaning the data, running the annotation, measuring agreement, hosting a Kaggle competition for our
classmates, and finally this system.

It is a class project, not a product. It is right about half the time on a hard, subjective five-way task
(humans annotating the same messages agreed only moderately), so read section 5 before relying on it.

## 2. Usage

### Use it in the browser

Open **https://convosense-tone-404093821594.us-central1.run.app**

1. Paste the customer's final message into **Customer's last message**.
2. Optionally paste the earlier turns into **Earlier conversation**, one after another, like
   `[customer] - My order never arrived | [agent] - Sorry! Please DM us your order number.`
   Context helps most with short replies ("ok", "thanks") and with sarcasm.
3. Click **Classify tone**, or click one of the five examples under the form first.

You get the predicted tone, a bar for each of the five tones, and a sentence explaining the result.

If the app has not been used for a while, the first page load can take up to about 40 seconds while the server
starts. After that, a prediction takes about 0.2 seconds.

### How to read the output

- **The label** is the tone with the highest probability.
- **The confidence** is that probability. On our held-out test conversations, predictions above 80% were right
  about 3 times out of 4; predictions below 50% were right only about 1 time in 3. Most predictions fall
  between 35% and 70%.
- **Below 50%**, the app also names its second choice. Treat the answer as "one of these two".

### Example inputs and outputs

| Customer's last message | Earlier conversation | Output |
| --- | --- | --- |
| Thank you!! You guys are the best, the replacement arrived this morning | customer: headphones arrived broken; agent: sent a free replacement | **Appreciative or positive**, 91% |
| I want a manager NOW. Refund me today or I'm cancelling Prime and reporting this as fraud. | customer was charged twice and got no answer | **Escalatory or requesting immediate resolution**, 67% |
| Thanks Amazon... great job losing my package again | customer: order says delivered but is not here; agent: please wait 36 hours | **Frustrated or complaining**, 42% (second choice: Escalatory, 39%) |

The third one is the interesting case: the words are "thanks" and "great job", but the model reads the
sarcasm from the context and does not call it appreciative.

### Use it from code (API)

The app has an API. In Python:

```bash
pip install gradio_client
```

```python
from gradio_client import Client

client = Client(
    "https://convosense-tone-404093821594.us-central1.run.app/",
    httpx_kwargs={"timeout": 120},  # the first call after an idle period waits for the server to start
)
probabilities, explanation = client.predict(
    "Still no refund after two weeks. This is ridiculous.",                          # customer's last message
    "[customer] - Where is my refund? | [agent] - It can take 5-7 business days.",   # earlier conversation (optional, "" for none)
    api_name="/classify",
)
print(probabilities["label"])
for item in probabilities["confidences"]:
    print(f'{item["confidence"]:.2f}  {item["label"]}')
```

Output:

```text
Escalatory or requesting immediate resolution
0.56  Escalatory or requesting immediate resolution
0.31  Frustrated or complaining
0.08  Neutral or informational
0.04  Help-seeking or asking a question
0.01  Appreciative or positive
```

(This is also an example of the model's most common mistake: most people would call this message
Frustrated, not Escalatory. See section 5.)

The "Use via API" link at the bottom of the app shows the same call for JavaScript and `curl`.
Bad input (an empty message, a message with no words, more than 2,000 characters) returns an error with a
message that says what to fix.

### Run it on your own computer

You need Python 3.11 and about 2 GB of free disk space. No API key or account is needed.

```bash
git clone https://github.com/VenkatRepaka/CONVOSENSE.git
cd CONVOSENSE/app
pip install -r requirements.txt
python app.py
```

Then open http://127.0.0.1:7860. The first start downloads the model (about 500 MB) from the Hugging Face Hub.

With Docker instead: `docker build -t convosense app` and `docker run -p 7860:7860 convosense`.

## 3. Documentation

### How an input becomes an output

```mermaid
flowchart TD
    A["User input:<br/>last customer message + optional earlier conversation"] --> B{"Input checks:<br/>empty? no words? too long?"}
    B -- "fails" --> E["Helpful error message"]
    B -- "passes" --> C["Format as a text pair:<br/>(last message, last 1,000 characters of context)"]
    C --> D["Tokenizer, up to 256 tokens<br/>(oldest context is cut first)"]
    D --> F["Fine-tuned Twitter-RoBERTa<br/>(125M parameters, runs on CPU)"]
    F --> G["Softmax: one probability per tone"]
    G --> H["Output: tone name, confidence bars,<br/>plain-language explanation"]
```

- **Interface and API:** [Gradio](https://www.gradio.app/) ([app/app.py](app/app.py)). The same function serves the web
  page and the API.
- **Input formatting and prediction:** [app/convosense_tone.py](app/convosense_tone.py). The training script imports
  this same file, so text is prepared identically in training and in the app.
- **Model:** [`Lucifix/convosense-tone-roberta`](https://huggingface.co/Lucifix/convosense-tone-roberta), loaded from
  the Hugging Face Hub with [Transformers](https://huggingface.co/docs/transformers) and PyTorch (CPU). It is
  [`cardiffnlp/twitter-roberta-base-sentiment-latest`](https://huggingface.co/cardiffnlp/twitter-roberta-base-sentiment-latest)
  fine-tuned on our data. Details are in the [model card](docs/model_card.md).
- **Data:** the ConvoSense dataset, 506 labeled conversations (302 train, 103 validation, 101 test). Details are
  in the [dataset card](docs/dataset_card.md).
- **Hosting:** Google Cloud Run, built from [app/Dockerfile](app/Dockerfile): 2 vCPUs, 2 GB memory, no GPU, scales to
  zero when idle and to at most 2 instances.
- **Speed:** on the deployed system one prediction takes 0.16 to 0.26 seconds (about 0.5 seconds including the
  network round trip). The only slow case is the first request after an idle period (about 40 seconds), because
  a new server instance has to start and load the model. Keeping one instance always running removes that
  wait, at a cost of about $1 per day.

### Results of our competition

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

What the competition showed:

- **Models pretrained on tweets won.** The top and third-place entries both started from a RoBERTa model
  pretrained on tweets for sentiment; general sentence encoders (MiniLM, MPNet) and plain BERT did worse.
- **Fine-tuning beat frozen features**, but only with care about overfitting: both fine-tuned entries stopped
  after 3 to 5 epochs.
- **Simple TF-IDF models were hard to beat.** Only four of eleven participants beat our logistic regression
  baseline on the public leaderboard.
- **Scores are noisy.** With 50 public test items and only about 6 examples of the rarest tones, a couple of
  predictions move macro F1 by several points. Several participants saw gaps of 0.05 to 0.10 between their
  validation and public scores.

### Choosing the approach

We compared four candidates. Each was trained on the 302 training conversations and scored on the 103
validation conversations; timing is one prediction on a CPU
([src/phase3/compare_candidates.py](src/phase3/compare_candidates.py), results in
[outputs/phase3/candidates_validation.csv](outputs/phase3/candidates_validation.csv)).

| Candidate | Macro F1 | Accuracy | Seconds per prediction (CPU) | Model size | Paid API? |
| --- | ---: | ---: | ---: | ---: | --- |
| **Fine-tuned Twitter-RoBERTa** (chosen; idea from Khurram Shafique's run3) | **0.503** | 0.524 | 0.08 | 502 MB | No |
| Claude Opus 5.5, zero-shot with our guideline prompt (LLM baseline) | 0.472 | 0.495 | 2.34 | none | Yes |
| TF-IDF + logistic regression (our Phase 2a baseline) | 0.358 | 0.485 | 0.001 | 1.4 MB | No |
| Frozen Twitter-RoBERTa features + logistic regression (idea from Aseel Salameh's run3) | 0.345 | 0.388 | 0.03 | 499 MB | No |

**We chose the fine-tuned Twitter-RoBERTa model**, for three reasons:

1. **It is the most accurate candidate** on validation, and the same approach was the best submission in our
   competition.
2. **It is free and private to run.** The LLM is close in accuracy, but every prediction is a paid API call
   (about 1,300 input tokens, because the prompt carries our guidelines), the app would need a secret API key,
   and every customer message would be sent to a third party.
3. **It is about 30 times faster than the LLM** (0.08 s against 2.3 s) and runs on an ordinary CPU, so it fits
   the free tier of a cloud host.

Its cost compared with TF-IDF is size and speed: 500 MB instead of 1 MB, and 0.08 s instead of 0.001 s. For
an interactive tool that is a good trade for 15 points of macro F1.

How we trained it: [src/phase3/train_tone_model.py](src/phase3/train_tone_model.py). We scored validation after
each of 6 epochs (0.407, 0.320, 0.481, **0.503**, 0.478, 0.456), kept 4 epochs, and retrained on train +
validation. The LLM baseline is [src/phase3/llm_baseline_claude.py](src/phase3/llm_baseline_claude.py); unlike our
Phase 2a LLM baseline (GPT-5 pasted into a chat window, macro F1 0.447 on 50 of the test conversations), it
runs through code on every item.

### Repository layout

```text
app/                    The system: Gradio app, shared model code, Dockerfile, pinned requirements
src/phase3/             Train the model, run the LLM baseline, compare candidates, score submissions
src/pipeline/           Phase 1: build conversations from the raw tweets
src/annotation_analysis/ Phase 2a: agreement and ground-truth labels
src/baselines/          Phase 2a: majority, random and TF-IDF baselines
src/competition/        Phase 2a: build the Kaggle files
competition/            Train / validation / test files, splits, baseline and Phase 3 submissions
baselines/              Baseline scores; baselines/llm_claude/ holds the cached LLM responses
outputs/                Agreement scores, label distributions, Phase 3 comparison tables
docs/                   Dataset card, model card, data pipeline, ground-truth method, course handouts
```

### Reproducing the model and the comparison

```bash
pip install -r requirements-phase3.txt
python src/phase3/train_tone_model.py --mode select --epochs 6   # validation score per epoch (about 17 min on CPU)
python src/phase3/train_tone_model.py --mode final --epochs 4    # final model in models/ (about 15 min)
python src/phase3/llm_baseline_claude.py                         # uses cached responses; no API key needed
python src/phase3/compare_candidates.py                          # the comparison table
```

To run the app with a model you trained yourself, set the `MODEL_ID` environment variable to its folder
(`models/convosense-tone-roberta`) before starting `app.py`. All seeds are fixed at 42.

## 4. Contributions

**What Team 9 built**

- **Task and guidelines:** the five-tone scheme and the annotation guidelines, with real examples and an
  order of precedence for mixed messages.
- **Data pipeline:** code that turns 2.8 million raw tweets into 25,421 clean, multi-turn AmazonHelp
  conversations (thread grouping, speaker labels, language filtering and translation).
- **Annotation:** Potato annotation packages with a shared overlap set, collected from seven annotators
  (682 labels on 506 conversations).
- **Analysis:** agreement scores (Krippendorff's alpha 0.43), the reliability-weighted vote for ground truth,
  and the label-distribution analysis.
- **Competition:** the stratified train / validation / test split, the Kaggle competition, and three baselines.
- **This system:** our own training code for the final model, the full-coverage LLM baseline, the candidate
  comparison, the Gradio app with its input checks and API, the Docker image and the Cloud Run deployment,
  and the dataset card, model card and this guide.

**What came from others**

- **Khurram Shafique** (classmate): the approach behind our final model. His Phase 2b run3, fine-tuning the
  Twitter-RoBERTa sentiment model end to end, was the best submission to our competition. We used his idea
  and base model; the training code is ours, and we added the earlier conversation as a second input.
- **Aseel Salameh** (classmate): showed that the same tweet-pretrained model beats general sentence encoders
  on our data, which supported the choice of base model. Her frozen-features variant is one of our four
  compared candidates.
- **All eleven competition participants**, whose runs and write-ups are the basis of the results section.
- **Seven classmates** who annotated the data.
- **Base model:** [`cardiffnlp/twitter-roberta-base-sentiment-latest`](https://huggingface.co/cardiffnlp/twitter-roberta-base-sentiment-latest)
  by Cardiff NLP (Loureiro et al., 2022), CC BY 4.0.
- **Source data:** [Customer Support on Twitter](https://www.kaggle.com/datasets/thoughtvector/customer-support-on-twitter)
  (Kaggle, `thoughtvector`), CC BY-NC-SA 4.0.
- **Tools:** Gradio, Hugging Face Transformers, PyTorch, scikit-learn, Potato (annotation), fastText and
  Argos Translate (language filtering), Claude Opus 5.5 through the Anthropic API (LLM baseline), Google
  Cloud Run (hosting).
- **Generative AI:** Claude Code was used to write and debug code and to draft documentation; see the team's
  generative AI statement.

## 5. Limitations

**It is wrong about half the time.** Validation accuracy is 52% and macro F1 is 0.50. That is far better than
always guessing "Frustrated" (0.12 macro F1), but it is not reliable enough to act on alone. Five-way tone is
hard: our seven annotators reached only moderate agreement (Krippendorff's alpha 0.43, 57% pairwise
agreement), and they disagreed on 27 of the 30 conversations they all labeled.

**It over-calls "Escalatory".** The model's most common mistake on test conversations is labeling a
Frustrated message as Escalatory. Example: "You keep me updated about this fraud." (labeled Frustrated;
the model says Escalatory, 61%). The word "fraud" is one of the escalation cues in our guidelines, and the
model has learned the cue without the judgment about whether the customer is making a demand. This is
also the pair our annotators disagreed on most.

**It leans on polite words.** A message that ends with thanks is often called Appreciative even when the
customer is really asking for something. Example: "Ok. Thanks It would be great if you could help me with
customer care detail" (labeled Help-seeking; the model says Appreciative, 63%).

**"Neutral" is the weakest tone.** Neutral messages get scattered across Help-seeking, Frustrated and
Escalatory. Neutral is defined by what is *absent* (no emotion, no question, no demand), which is hard to
learn from 65 examples.

**Some of its "mistakes" are label problems.** Most conversations were labeled by a single annotator, and
some labels are debatable. Example: "Thank you for the response. Finally found a number which I called and
was assisted. Thank you" is labeled Help-seeking in our test set; the model says Appreciative with 90%
confidence, and we think the model is right. So measured accuracy understates the model a little, and no
model can score much above the level at which annotators agree with each other.

**Narrow training data.** One company (Amazon), one platform (Twitter), late 2017, English, 405 training
conversations. Expect worse results on other companies' customers, on email or live chat, on newer slang,
and on other languages. Very long messages are cut to 256 tokens.

**Context is optional but matters.** Without the earlier conversation, short replies ("ok", "thanks") and
sarcasm can be read literally.

**Who should not use it.** Do not use it to make automatic decisions about customers (refunds, bans,
priority) without a person checking, to judge anyone's emotional state, or to monitor individuals. It labels
the tone of a piece of text, nothing more.

## Licenses

- **Code:** MIT ([LICENSE](LICENSE)).
- **Data and labels:** CC BY-NC-SA 4.0, the license of the source dataset (non-commercial, attribution,
  share-alike). Twitter's terms apply to the tweet text.
- **Model:** CC BY-NC-SA 4.0, because it is trained on that data. The base model is CC BY 4.0.
