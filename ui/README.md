# ConvoSense User Guide: A Web App for Reading Customer Tone in Support Conversations

This folder holds the ConvoSense system: a web app (with an API) that reads a customer-support conversation
and tells you **how the customer sounds in their last message**: appreciative, neutral, help-seeking,
frustrated or escalatory.

This README is the user guide for the system. The [main README](../README.md) covers the whole project,
including how the data was collected and annotated.

| What | Where |
| --- | --- |
| **Try the system** (web app and API) | https://convosense-tone-404093821594.us-central1.run.app |
| **Model** and model card | https://huggingface.co/Lucifix/convosense-tone-roberta ([card in this repo](../docs/model_card.md)) |
| **Dataset** and dataset card | https://huggingface.co/datasets/Lucifix/convosense-customer-tone ([card in this repo](../docs/dataset_card.md)) |
| **Code** | https://github.com/VenkatRepaka/CONVOSENSE ([ui/](.) is the system, [src/phase3/](../src/phase3/) trains and evaluates the model) |
| **Whole project** | the [main README](../README.md), also as a PDF: [docs/user_guide.pdf](../docs/user_guide.pdf) |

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
annotators using our own guidelines. We built the whole pipeline: defining the task, collecting
and cleaning the data, running the annotation, measuring agreement, hosting a Kaggle competition for our
classmates, and finally this system.

It is not a product. It is right a little under half the time on a hard, subjective
five-way task (45 of our 101 test conversations; humans annotating the same messages agreed only
moderately), so read section 5 before relying on it.

## 2. Usage

### Use it in the browser

Open **https://convosense-tone-404093821594.us-central1.run.app**

1. On the **Try it** tab, paste the customer's final message into **Customer's last message**.
2. Optionally open **Earlier conversation** and paste the earlier turns, one after another, like
   `[customer] - My order never arrived | [agent] - Sorry! Please DM us your order number.`
   Context helps most with short replies ("ok", "thanks") and with sarcasm.
3. Click **Classify tone**. Or first open one of the two example sections above the form and click a row: the
   section closes and the page scrolls to the conversation preview, just under **Classify tone**.

The two example sections on **Try it** hold real conversations from our test set, so you can try the model
without typing anything. They sit at the top of the tab, above the message box, and start closed.

To test one: click the section's title to open it, then click a row. The message and the earlier conversation
fill the form, the section closes, and the page scrolls to the conversation preview under the form. Click
**Classify tone** to see the result.

The two sections are:

- **Demo: 2 the model gets right, 3 it gets wrong.** Five conversations, each with a note saying whether the
  model is right and what our label is. They show what the model does well and where it fails, including a
  sarcastic message it takes literally.
- **Examples from our test set: one per tone, then sarcasm.** One conversation for each of the five tones, and
  a sarcastic one ("Still no contact.. Great job!"). Two of them show why the earlier conversation matters:
  without it, the model reads the Neutral example as Frustrated and the sarcastic one as Appreciative.

You get a result card with the predicted tone, what that tone means, the confidence with a High / Medium /
Low band, and the runner-up tone; a bar for each of the five tones; and, when you gave context, a box showing
how the answer changes with and without it.

The other tabs:

| Tab | What it shows |
| --- | --- |
| **Why this label?** | Which words and earlier turns moved the score. The app deletes one word at a time and asks the model again. **Explain which tone?** shows why the model did *not* pick another tone |
| **Demo tour** | Five real test conversations, three the model gets right and two it gets wrong, each with the annotators' label. Pick a step, then **Run the model** |
| **Dataset** | All 506 conversations by split and tone; for the test split, the model's answer next to the annotators'. Click a row to read the whole thread: replies after the classified message are dimmed, because the model does not read them |
| **Models & leaderboard** | The model in the app, the candidate comparison, and every competition run scored on the full test set |
| **How it works** | The pipeline, the five tones, how to read the confidence, and the API |
| **Limitations** | How often each tone is caught, and the known failure patterns |

Shortcuts between tabs:

- **🔍 Why this label? Explain it word by word →**, under the result on **Try it** and on **Demo tour**, opens
  the **Why this label?** tab with the same conversation and explains it straight away.
- **Open in Try it**, on the **Dataset** tab after you click a row, copies that conversation into the **Try it**
  form so you can classify it yourself.
- On **Why this label?**, open **Demo-tour conversations** and click a row to fill the form with one of the tour
  conversations; the page scrolls to **Explain**.
- The **GitHub** button at the top right of every page links back to this repository.

A prediction takes 0.1 to 0.4 seconds on the server. The server shuts
down when nobody is using it, so the first visit after a quiet period can take a minute or more to load; after that
the app responds normally.

### How to read the output

- **The label** is the tone with the highest probability.
- **The confidence** is that probability. On our 101 held-out test conversations, predictions above 80% were
  right about 3 times out of 4 (10 of 13); predictions between 50% and 80% were right about half the time
  (16 of 35); predictions below 50% were right only about 1 time in 3 (19 of 53). Half of all predictions are
  below 50%.
- **The band** on the result card follows those numbers: High (80% or more), Medium (50% to 80%) and Low
  (under 50%). The card always names the runner-up tone; below 50%, treat the answer as "one of these two".

### Example inputs and outputs

All five are real conversations from our test set (the **Demo** section of the **Try it** tab). The output is
the model's actual answer; "Our label" is what the annotators chose.

| Customer's last message | Earlier conversation (short) | Output | Our label |
| --- | --- | --- | --- |
| Just spoke and it got resolved in a minute !! Thanks alot | customer: a game needs an Xbox 360 hard drive and can't be returned; agent: please report it to our support team | **Appreciative**, 88%, High (runner-up: Help-seeking, 7%) | Appreciative ✓ |
| I don't have time to fill any of your forms. I am sick and tired of you | customer: pls look into this asap; agent: please fill this form; we can't access your account via Twitter | **Escalatory**, 59%, Medium (runner-up: Frustrated, 30%) | Escalatory ✓ |
| Ok. Thanks It would be great if you could help me with customer care detail | customer: an earphone stopped working; agent: the return window has expired, contact the manufacturer | **Appreciative**, 63%, Medium (runner-up: Help-seeking, 25%) | Help-seeking ✗ |
| the service center confirmed the product is not genuine. I believe I have explained enough and its you who'll tell me wht went wrong | customer: bought a phone that is not genuine; agent: could you let me know what went wrong? | **Escalatory**, 45%, Low (runner-up: Frustrated, 36%) | Frustrated ✗ |
| Okay 😮... But hey.. thanks for your ears 🙄 | customer: wants white earphones swapped for black ones; agent: replacements can't be done | **Appreciative**, 82%, High (runner-up: Help-seeking, 10%) | Help-seeking ✗ |

The mistakes show the model's weak spots. In the third row, "Thanks" outweighs the request that follows it
(deleting that one word turns the answer into Help-seeking). In the fourth, Frustrated and Escalatory are
close, and five of seven annotators chose Frustrated. In the last row, the model misses the sarcasm: it reads
"thanks" and does not notice the 🙄.

### Use it from code (API)

The app has an API. In Python:

```bash
pip install gradio_client
```

```python
from gradio_client import Client

client = Client(
    "https://convosense-tone-404093821594.us-central1.run.app/",
    httpx_kwargs={"timeout": 120},  # generous, in case a new server instance has to start
)
result = client.predict(
    "Still no refund after two weeks. This is ridiculous.",                          # customer's last message
    "[customer] - Where is my refund? | [agent] - It can take 5-7 business days.",   # earlier conversation (optional, "" for none)
    api_name="/predict",
)
print(result["tone"], result["confidence"], result["confidence_band"])
for tone, probability in result["probabilities"].items():
    print(f"{probability:.2f}  {tone}")
```

Output:

```text
Escalatory or requesting immediate resolution 0.5617 Medium
0.01  Appreciative or positive
0.08  Neutral or informational
0.04  Help-seeking or asking a question
0.31  Frustrated or complaining
0.56  Escalatory or requesting immediate resolution
```

`/predict` returns plain JSON: `tone`, `confidence`, `confidence_band`, `probabilities` (all five tones) and
`seconds`.

(This is also an example of the model's most common mistake: most people would call this message
Frustrated, not Escalatory. See section 5.)

The "Use via API" link at the bottom of the app shows the same call for JavaScript and `curl`.
Bad input (an empty message, a message with no words, or more than 2,000 characters of message and context
together) returns an error with a message that says what to fix.

### Run it on your own computer

You need Python 3.11 and about 2 GB of free disk space. No API key or account is needed.

```bash
git clone https://github.com/VenkatRepaka/CONVOSENSE.git
cd CONVOSENSE
pip install -r ui/requirements.txt
python ui/app.py
```

Then open http://127.0.0.1:7860. The first start downloads the model (about 500 MB) from the Hugging Face Hub.

With Docker instead, from the repository root: `docker build -f ui/Dockerfile -t convosense-ui .` and
`docker run -p 7860:7860 convosense-ui`.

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

- **Interface and API:** [Gradio](https://www.gradio.app/) ([ui/app.py](../ui/app.py)). The web page
  and the `/predict` API run the same input checks and the same model call.
- **Input formatting and prediction:** [app/convosense_tone.py](../app/convosense_tone.py). The training script imports
  this same file, so text is prepared identically in training and in the app.
- **Model:** [`Lucifix/convosense-tone-roberta`](https://huggingface.co/Lucifix/convosense-tone-roberta), loaded from
  the Hugging Face Hub with [Transformers](https://huggingface.co/docs/transformers) and PyTorch (CPU). It is
  [`cardiffnlp/twitter-roberta-base-sentiment-latest`](https://huggingface.co/cardiffnlp/twitter-roberta-base-sentiment-latest)
  fine-tuned on our data. Details are in the [model card](../docs/model_card.md).
- **Data:** the [ConvoSense dataset](https://huggingface.co/datasets/Lucifix/convosense-customer-tone), 506 labeled
  conversations (302 train, 103 validation, 101 test). Details are in the [dataset card](../docs/dataset_card.md).
- **Hosting:** Google Cloud Run, built from [ui/Dockerfile](../ui/Dockerfile): 2 vCPUs, 2 GB memory, no GPU, no
  instance kept running when idle and at most 2.
- **Speed:** on the deployed system one prediction takes 0.1 to 0.4 seconds (about 1 second through the
  API, including the network round trip). Starting a new server instance took 77 seconds when we
  measured it, because it has to load the 500 MB model. We kept one instance running (about $1 per day) for the
  presentations. Since then the app scales to zero to save cost, so the first visitor after an idle period waits
  for that start.

### Results of our competition

Eleven classmates entered our Kaggle competition ("Customer Support Tone Classification", macro F1) and
submitted 21 runs. The table lists every run, together with our own baselines and models (in italics),
ordered by macro F1 on the **full test set** (101 conversations). The last two columns are the public half
(50 conversations) and the private half (51) that Kaggle showed.

| Participant | Run | Approach | Full test (101) | Public (50) | Private (51) |
| --- | --- | --- | ---: | ---: | ---: |
| *Team 9 (host)* | *llm-claude* | *LLM baseline: Claude Opus 5.5 zero-shot with our guideline prompt, through the API* | *0.541* | *0.541* | *0.530* |
| Khurram Shafique | run3 | Twitter-RoBERTa sentiment model, fine-tuned end to end | 0.464 | 0.475 | 0.454 |
| Elijah Zinsli | run3 | RoBERTa-large fine-tuned, with context, refit on train + validation | 0.462 | 0.462 | 0.456 |
| *Team 9 (host)* | *final-model* | *Our final model: Twitter-RoBERTa sentiment model fine-tuned on train + validation (the model in the app)* | *0.461* | *0.443* | *0.472* |
| Khurram Shafique | run4 | Mean of the class probabilities of run1, run2 and run3 | 0.454 | 0.391 | 0.508 |
| Khurram Shafique | run2 | MPNet embeddings (last message + conversation), MLP | 0.448 | 0.404 | 0.484 |
| *Team 9 (host)* | *llm-gpt5* | *Earlier LLM baseline: GPT-5 zero-shot, pasted into ChatGPT, 50 of the 101 test conversations* | *0.447 (on 50)* |  |  |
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

Where the numbers come from:

- Every row is scored by [src/phase3/score_submissions.py](../src/phase3/score_submissions.py) from the run's
  prediction file and the Kaggle answer key. Participants' files are the ones they submitted, downloaded from
  Kaggle by the host ([competition/phase3/submissions/participants/](../competition/phase3/submissions/participants/)).
  For every Kaggle submission the script checks that its public and private scores equal the ones Kaggle
  computed, and they all do.
- Run names and descriptions are from each participant's write-up
  ([competition/phase3/runs.csv](../competition/phase3/runs.csv)).
- The earlier GPT-5 LLM baseline was run on 50 test conversations only, so it has one score.

What the competition showed:

- **Fine-tuned transformers were the best trained models.** The two best participant runs are Khurram
  Shafique's fine-tuned Twitter-RoBERTa (0.464) and Elijah Zinsli's fine-tuned RoBERTa-large (0.462). They
  are also the only participant runs above 0.45 on both halves. Our final model uses Khurram's approach and
  scores almost the same (0.461).
- **A zero-shot LLM with our annotation guidelines in the prompt beat every trained model**, including ours:
  0.541 on the full test set.
- **Simple TF-IDF models were hard to beat.** Only five runs, from three participants, beat our TF-IDF +
  logistic regression baseline (0.428) on the full test set.
- **The half you look at changes the ranking.** The same run moves by 0.07 on average between the public and
  the private half, and by up to 0.16. William Elder's run1, which finished first on Kaggle's final (private)
  leaderboard, is seventh among participant runs on the full test set, and the run with the best private
  score, Khurram's run4, is third. Each half has only 5 or 6 examples of the rarest tones, so two or three
  predictions move macro F1 by several points. The full test set is steadier, but differences of a few
  points are still not meaningful.

### Which test conversations were hardest

We looked at which test conversations the 21 participant runs got wrong, and at how those conversations were
annotated ([src/phase3/error_analysis.py](../src/phase3/error_analysis.py), results in
[outputs/phase3/hardest_test_items.csv](../outputs/phase3/hardest_test_items.csv)).

- **61 of the 101 test conversations were missed by at least half of the runs, 17 by at least 19 of the 21,
  and 8 by every run.** No conversation was predicted correctly by every run.
- **Neutral and Escalatory are the hard tones.** On average a Neutral conversation was missed by 86% of the
  runs and an Escalatory one by 73%, against 61% for Help-seeking, 47% for Frustrated and 35% for
  Appreciative. Four of the 8 conversations that every run missed are Neutral.
- **The usual wrong answer is Frustrated**, the most common tone: Escalatory read as Frustrated (11 of the 61
  hard conversations), Neutral read as Frustrated (11) and Help-seeking read as Frustrated (8). The
  other common mix-up is Frustrated read as Help-seeking (8).
- **Did the annotators disagree on them?** We can only check this for the 11 test conversations that six or
  seven annotators labeled; the other 90 have a single annotator. On at least 9 of those 11 the annotators did
  not all agree, and the runs were wrong on those 9 half the time (50%), against 31% on the other 2. So where annotators disagree, models struggle too. Eleven conversations is a small sample.
- **Single-annotator labels look noisier.** All 8 conversations that every run missed have one annotator, and
  runs were wrong more often on single-annotator conversations (59%) than on voted ones (46%). Some of those
  8 labels are debatable. A message that ends "...not sure how to gift it when the box looks so awful due to
  being opened and stickered to death. Any advice?" is labeled Neutral, and 19 of the 21 runs called it
  Help-seeking. "Not exactly a help service" is labeled Help-seeking, and 18 of the 21 runs called it
  Frustrated. So part of the measured error is label noise, not model error.

### Choosing the approach

We compared four candidates. To choose, each was trained on the 302 training conversations and scored on the
103 validation conversations; timing is one prediction on a CPU
([src/phase3/compare_candidates.py](../src/phase3/compare_candidates.py), results in
[outputs/phase3/candidates_validation.csv](../outputs/phase3/candidates_validation.csv)). The test column was added
afterwards, when we had the answer key: each trained candidate was refit on train + validation and scored
on the 101 test conversations.

| Candidate | Validation macro F1 | Validation accuracy | Test macro F1 | Seconds per prediction (CPU) | Model size | Paid API? |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| **Fine-tuned Twitter-RoBERTa** (chosen; idea from Khurram Shafique's run3) | **0.503** | 0.524 | 0.461 | 0.09 | 502 MB | No |
| Claude Opus 5.5, zero-shot with our guideline prompt (LLM baseline) | 0.472 | 0.495 | **0.541** | 2.34 | none | Yes |
| TF-IDF + logistic regression (our competition baseline, re-run) | 0.358 | 0.485 | 0.402 | 0.002 | 1.4 MB | No |
| Frozen Twitter-RoBERTa features + logistic regression (idea from Aseel Salameh's run3) | 0.345 | 0.388 | 0.400 | 0.04 | 499 MB | No |

**We chose the fine-tuned Twitter-RoBERTa model**, for three reasons:

1. **It was the most accurate candidate on validation**, which is the data we had when we chose, and the same
   approach was the best participant run in our competition (Khurram Shafique's run3, 0.464 on the full test
   set).
2. **It is free and private to run.** With the LLM, every prediction is a paid API call (about 1,300 input
   tokens, because the prompt carries our guidelines), the app would need a secret API key, and every
   customer message would be sent to a third party.
3. **It is about 25 times faster than the LLM** (0.09 s against 2.3 s) and runs on an ordinary CPU with no
   GPU.

**The test set does not confirm reason 1.** On the 101 test conversations the LLM baseline scores higher
than our model (0.541 against 0.461 macro F1; 56 against 45 correct). The test set is small, so the gap is
not certain (resampling the test conversations 5,000 times gives a 95% interval of -0.03 to +0.19 for the
difference, and the LLM is ahead in 93% of the resamples), but the fair reading is that the LLM is probably
the more accurate of the two. We kept our choice because we made it on validation data, as one should,
and because reasons 2 and 3 do not depend on the score: an app that anyone can run with two commands, with
no key and no cost per message, was the goal. Someone who needs the best accuracy and can pay per message
should use the LLM approach in [src/phase3/llm_baseline_claude.py](../src/phase3/llm_baseline_claude.py).

Its cost compared with TF-IDF is size and speed: 500 MB instead of 1 MB, and 0.09 s instead of 0.002 s. For
an interactive tool that is a fair trade for 6 points of macro F1 on the test set (15 on validation).

How we trained it: [src/phase3/train_tone_model.py](../src/phase3/train_tone_model.py). We scored validation after
each of 6 epochs (0.407, 0.320, 0.481, **0.503**, 0.478, 0.456), kept 4 epochs, and retrained on train +
validation. The training settings:

| Setting | Value |
| --- | --- |
| Base model | `cardiffnlp/twitter-roberta-base-sentiment-latest`, with a new 5-way output layer |
| Training data | 302 training conversations to choose the epochs; then all 405 (train + validation) for the final model. The 101 test conversations were not used |
| Input | Text pair (customer's last message, earlier conversation), up to 256 tokens; context cut to its last 1,000 characters, oldest part cut first |
| Loss | Cross-entropy with balanced class weights, so the rare tones count more |
| Optimizer | AdamW, learning rate 3e-5, weight decay 0.01 |
| Batch size | 16 |
| Schedule | Linear, with 10% warm-up |
| Gradient clipping | 1.0 |
| Epochs | 4 (best of 6 on validation) |
| Seed | 42 |
| Hardware and time | CPU only, about 15 minutes for the final run |

The LLM baseline is [src/phase3/llm_baseline_claude.py](../src/phase3/llm_baseline_claude.py); unlike our
earlier LLM baseline (GPT-5 pasted into a chat window, macro F1 0.447 on 50 of the test conversations), it
runs through code on every item.

### Files

```text
ui/app.py                     The Gradio app and its API
ui/Dockerfile                 The image deployed to Cloud Run (build it from the repository root)
ui/Dockerfile.dockerignore    Keeps the image to the files the app needs
ui/requirements.txt           Pinned package versions for the app
ui/dataset/                   Train / validation / test files shown on the Dataset tab
ui/participant_code_links.csv Code links for the competition runs on the leaderboard tab
app/convosense_tone.py        Shared model code: input formatting and prediction, used by the app and training
src/phase3/                   Train the model, run the LLM baseline, compare candidates, score submissions
outputs/phase3/               Results tables; the app reads the candidate comparison and the leaderboard from here
docs/model_card.md            Model card
docs/dataset_card.md          Dataset card
```

### Reproducing the model and the comparison

```bash
pip install -r requirements-phase3.txt
python src/phase3/train_tone_model.py --mode select --epochs 6   # validation score per epoch (about 17 min on CPU)
python src/phase3/train_tone_model.py --mode final --epochs 4    # final model in models/ (about 15 min)
python src/phase3/llm_baseline_claude.py                         # uses cached responses; no API key needed
python src/phase3/compare_candidates.py                          # the comparison table
```

The leaderboard, the test column of the comparison table and the hardest-conversations analysis need the
Kaggle answer key (the test labels are also in the dataset on Hugging Face) and the annotators' individual
labels, which are not in this repository:

```bash
python src/phase3/predict_test.py                                # final model's predictions for the test set
python src/phase3/score_submissions.py --solution solution.csv --runs competition/phase3/runs.csv
python src/phase3/error_analysis.py --solution solution.csv --runs competition/phase3/runs.csv --annotations outputs
python src/phase3/compare_candidates.py --solution solution.csv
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
  comparison, the Gradio app (input checks, word-by-word explanations, demo tour, dataset browser,
  leaderboard and API), the Docker image and the Cloud Run deployment, and the dataset card, model card and
  this guide.

**What came from others**

- **Khurram Shafique** (classmate): the approach behind our final model. His run3, fine-tuning the
  Twitter-RoBERTa sentiment model end to end, was the best participant run in our competition (0.464 macro F1
  on the full test set). We used his recipe: the base model, the input (last message paired with the earlier
  conversation) and the main settings. The training code is ours, and our changes are small: a 256-token
  input limit instead of 192, 4 epochs instead of 3, and a final retraining on train + validation. The two
  models score the same within noise on the test set.
- **Aseel Salameh** (classmate): showed that the same tweet-pretrained model beats general sentence encoders
  on our data, which supported the choice of base model. Her frozen-features variant is one of our four
  compared candidates.
- **All eleven competition participants**, whose 21 runs and write-ups are the basis of the results section:
  Khurram Shafique, William Elder, Elijah Zinsli, Ian Slackta, Jaqueline Marroquin, Daud Jan, Aseel Salameh,
  Cross Pui, Rafat Saeed, Luke Stemmerich and Bradley Moore.
- **Seven classmates** who annotated the data.
- **Base model:** [`cardiffnlp/twitter-roberta-base-sentiment-latest`](https://huggingface.co/cardiffnlp/twitter-roberta-base-sentiment-latest)
  by Cardiff NLP (Loureiro et al., 2022), CC BY 4.0.
- **Source data:** [Customer Support on Twitter](https://www.kaggle.com/datasets/thoughtvector/customer-support-on-twitter)
  (Kaggle, `thoughtvector`), CC BY-NC-SA 4.0.
- **Tools:** Gradio, Hugging Face Transformers, PyTorch, scikit-learn, Potato (annotation), fastText and
  Argos Translate (language filtering), Claude Opus 5.5 through the Anthropic API (LLM baseline), Google
  Cloud Run (hosting).
- **Generative AI:** Claude Code was used to write and debug code and to draft documentation; see the team's
  generative AI statement, [AI_LOG.md](AI_LOG.md).

## 5. Limitations

**It is wrong more than half the time.** On the 101 test conversations its accuracy is 45% and its macro F1
is 0.46 (on validation: 52% and 0.50). That is far better than always guessing "Frustrated" (0.12 macro F1),
but it is not reliable enough to act on alone, and a zero-shot LLM did better on the same test set (0.54; see
section 3). Five-way tone is hard: our seven annotators reached only moderate agreement (Krippendorff's alpha
0.43, 57% pairwise agreement), and they disagreed on 27 of the 30 conversations that six or seven of them
labeled.

**It over-calls "Escalatory".** The model's most common mistake on test conversations is labeling a
Frustrated message as Escalatory: it did this for 19 of the 43 Frustrated test conversations and got only 11
of them right. Example: "You keep me updated about this fraud." (labeled Frustrated;
the model says Escalatory, 61%). The word "fraud" is one of the escalation cues in our guidelines, and the
model has learned the cue without the judgment about whether the customer is making a demand. This is
also the pair our annotators disagreed on most.

**It leans on polite words.** A message that ends with thanks is often called Appreciative even when the
customer is really asking for something. Example: "Ok. Thanks It would be great if you could help me with
customer care detail" (labeled Help-seeking; the model says Appreciative, 63%).

**"Neutral" is the weakest tone.** Only 3 of the 16 Neutral test conversations were recognized (F1 0.21);
the rest were scattered across Help-seeking, Frustrated and Escalatory. Neutral is defined by what is
*absent* (no emotion, no question, no demand), which is hard to learn from 65 examples. Appreciative is the
strongest tone: all 11 were recognized (F1 0.79).

**Some of its "mistakes" are label problems.** Most conversations were labeled by a single annotator, and
some labels are debatable. Example: "Thank you for the response. Finally found a number which I called and
was assisted. Thank you" is labeled Help-seeking in our test set; the model says Appreciative with 90%
confidence, and we think the model is right. Of the 101 test conversations, 90 were labeled by one
annotator, and every one of the 8 conversations that all 21 competition runs got wrong is among them
(section 3). So measured accuracy understates every model a little, and no model can score much above the
level at which annotators agree with each other.

**Narrow training data.** One company (Amazon), one platform (Twitter), late 2017, English, 405 training
conversations. Expect worse results on other companies' customers, on email or live chat, on newer slang,
and on other languages. Very long messages are cut to 256 tokens.

**Context is optional but matters.** Without the earlier conversation, short replies ("ok", "thanks") and
sarcasm can be read literally.

**Who should not use it.** Do not use it to make automatic decisions about customers (refunds, bans,
priority) without a person checking, to judge anyone's emotional state, or to monitor individuals. It labels
the tone of a piece of text, nothing more.

## Licenses

- **Code:** MIT ([LICENSE](../LICENSE)).
- **Data and labels:** CC BY-NC-SA 4.0, the license of the source dataset (non-commercial, attribution,
  share-alike). Twitter's terms apply to the tweet text.
- **Model:** CC BY-NC-SA 4.0, because it is trained on that data. The base model is CC BY 4.0.
