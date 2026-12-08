# ConvoSense: 5-minute talk script

A casual walkthrough of the app, starting with the data. Simple English, short sentences.
About 693 spoken words: about 4½ minutes of talking plus 20–30 seconds of clicking, so just under 5 minutes.
**Bold lines** = what to click. Quotes = what to say. Times add up as you go.

Before you start: open the app, press **Classify tone** once (so it's warmed up), then go to the **Dataset** tab.
The demo uses tour steps 1 and 4 (both real test messages), so check them once before you start.

The handout asks the demo to cover three things. Where each one is in this script:

| Handout asks for | Where in this script |
| --- | --- |
| The task and the dataset | 0:00 – 1:55 (Dataset tab) |
| The results and why we chose this approach | 1:55 – 3:25 (Models & leaderboard tab) |
| One input the app gets right | 3:25 – 4:35, tour step 1: Appreciative, 88%, same as our label |
| One input the app gets wrong | 3:25 – 4:35, tour step 4: the model says Appreciative (63%), our label is Help-seeking |

If you run short of time, cut the **Why this label?** part, never the mistake itself.

---

## 0:00 – 0:55 · The data: where it's from and why we picked it

**Show: Dataset tab, the table with 506 conversations.**

> Hi everyone! Support teams get thousands of messages a day, and the angry ones should reach a real
> person first. Our app helps with that. It reads a support conversation and tells you the **tone of the customer's last
> message**.
>
> Our data comes from a public Kaggle dataset called **Customer Support on Twitter**. It has around
> **2.8 million tweets** between customers and the support teams of **108 companies**, from the end of 2017.
>
> Why this one? First, it's real. Second, every tweet says which tweet it
> replies to, so we could rebuild **whole conversations**. That matters, because "thanks a lot" can be
> real thanks or sarcasm, and only the earlier messages tell you which. And third, it's free to use for
> school projects like ours.

## 0:55 – 1:20 · From 2.8 million tweets to 506 labeled conversations

**Show: in the Dataset tab, pick Split = Test, then click a row to read it.** The whole thread opens on the right; any replies after the highlighted message are dimmed, because the model doesn't read them.

> We kept only **Amazon's support account**, cleaned the text, and kept real back-and-forth chats. That
> left about **25,000 conversations**. **Seven of us annotated** them using rules we wrote, and we ended up
> with **506 labeled conversations**, split into train, validation and test. All of it is inside this app.

## 1:20 – 1:55 · Why this is hard

**Show: stay on the Dataset tab, point at the Frustrated row (43%).**

> And honestly, this task is hard. Even for people. When we labeled the same messages, we only agreed
> **moderately**. Why? The tones overlap. Where does "frustrated" end and "escalating" start? People use
> sarcasm. A polite "thank you" might not mean they're happy. And almost half the data
> is "Frustrated", so we use **macro F1**, which treats all five tones equally. That way a model can't
> win by just saying "Frustrated" every time.

## 1:55 – 3:25 · Which approach we chose, and why

**Show: Models & leaderboard tab, the leaderboard at the bottom first.**

> Here's every model scored on our full test set, best first. The trained models go from about **0.2 up to
> 0.46**, and the fine-tuned RoBERTa models are at the top: **Khurram's** at 0.464 and
> **Elijah's** at 0.462.

**Scroll up to the candidate comparison table.**

> To pick one, we compared our options on **validation** data. The test set is only for the final score.
>
> Two simple models, word-counting TF-IDF and a frozen RoBERTa, scored only about **0.35**.
> RoBERTa **fine-tuned** end to end, that was **Khurram's idea**: the whole model learns from our labels,
> and it reads the last message together with the earlier chat. **0.50**, the best.
> Claude, with all our labeling rules in the prompt: **0.47**.
>
> So we chose the fine-tuned RoBERTa. It was the best on validation, it's free, and it runs on a normal
> CPU: about **0.1 seconds** per message, against **2.3 seconds** for Claude.
> What about **Elijah's** RoBERTa-large? Same test score as ours, but three times bigger and three times
> slower. So, no reason to pick it.
> Yes, on the test set Claude ended up higher, **0.54** against our **0.46**. But with Claude every
> message is a paid API call with a long prompt. For a support team with thousands of messages a day,
> free and fast wins.

## 3:25 – 4:35 · Live demo: one it gets right, one it gets wrong

**Show: Demo tour tab, click "1 · A clear thank-you", then click Run the model.** The answer only appears after **Run the model**. Point at the green "✓ Matches our annotators' label" line.

> Let's try some real test messages. "Just spoke and it got resolved in a minute!! Thanks a lot." The model says **Appreciative**, 88% sure,
> and our annotator said the same. Correct!

**Click: "4 · Mistake: the 'thanks' trap", then click Run the model again.** Point at the red "✗ Differs from our annotators' label: Help-seeking" line.

> Now one it gets wrong. "Ok. Thanks. It would be great if you could help me with customer care detail."
> The model says **Appreciative**, 63%. But look, they're clearly still **asking for help**. That's our label:
> **Help-seeking**. Their earphones broke, and the return window has expired.

**Click: Why this label? tab → open "Demo-tour conversations: click one, then Explain" → click the "Ok. Thanks…" row. The section closes and the page scrolls to the form. Click Explain.**

> So why did it get it wrong? Look at the top: **one word does most of it**. Without "Thanks", Appreciative drops
> from 63% to 22%, and the model says Help-seeking. In our training data, messages with "thank" are labeled
> Appreciative more than anything else. So the model learned "thanks" means happy, and it misses the request
> right after it. Our own rules warn about this: a polite thanks is not real appreciation.

## 4:35 – 4:55 · Wrap-up

**Show: Limitations tab.**

> So, it's not perfect. It's right on about **45 out of 101** test conversations. But: real public data,
> seven annotators, and a small free model. The whole app, model and data included, fits in one Docker image and doesn't even need the
> internet. Thanks! Happy to take questions.

---

## Numbers to have ready (for questions)

| Question | Answer |
| --- | --- |
| Where's the data from? | Kaggle, "Customer Support on Twitter" by Thought Vector (CC BY-NC-SA 4.0) |
| How big is the original? | 2,811,774 tweets, 108 companies, Oct–Dec 2017 |
| After cleaning (Amazon only, real back-and-forth) | 25,421 conversations |
| How much did you label? | 506 conversations, 682 labels, 7 annotators |
| Split | 302 train / 103 validation / 101 test |
| How much did annotators agree? | Krippendorff's alpha 0.43 (moderate) |
| Your model | Twitter-RoBERTa fine-tuned on 405 conversations (Khurram's recipe); test macro F1 0.461, 45 of 101 right |
| Khurram's run3 | 0.464 on the same test set; differences: we use 256 tokens (he used 192), 4 epochs (he used 3), and retrain on train + validation |
| Elijah's RoBERTa-large | 0.462 on test (his submitted run, not re-trained by us). 355M parameters, 1,421 MB; 3.2× slower than ours on the same CPU (0.199 s against 0.062 s) |
| Claude | 0.541 on test but 0.472 on validation (ours 0.503); paid per message, about 2.3 s each |
| "Always say Frustrated" | 43% accuracy but only 0.12 macro F1 |
| The "thanks" mistake (tour step 4) | Model: Appreciative 63%, Help-seeking 25%. Label (one annotator): Help-seeking. Deleting "Thanks" drops Appreciative to 22% and flips the answer to Help-seeking. In train + validation, 29 of the 69 messages with "thank" are Appreciative, the largest group |
| Sarcastic mistake (Try it demo table) | "Okay 😮... But hey.. thanks for your ears 🙄", after the agent refuses a replacement. Model: Appreciative 82%. Label: Help-seeking. Without "thanks", Appreciative falls to 26% |
| Backup mistake (tour step 5) | "…I have explained enough and its you who'll tell me wht went wrong". Model: Escalatory 45%, Frustrated 36%. Label: Frustrated, by 5 of 7 annotators (1 Escalatory, 1 Help-seeking) |
| How fast is ours? | about 0.09 s per message on a laptop CPU, about 0.4 s on Cloud Run |
