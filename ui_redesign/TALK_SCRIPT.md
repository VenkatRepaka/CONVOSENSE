# ConvoSense: 4½-minute talk script

A casual walkthrough of the app, starting with the data. Simple English, short sentences.
About 618 spoken words: around 4 minutes of talking plus 30 seconds of clicking, so 4½ minutes in total.
**Bold lines** = what to click. Quotes = what to say. Times add up as you go.

Before you start: open the app, press **Classify tone** once (so it's warmed up), then go to the **Dataset** tab.

---

## 0:00 – 1:00 · The data: where it's from and why we picked it

**Show: Dataset tab, the table with 506 conversations.**

> Hi everyone! Imagine you work in customer support. You get thousands of messages a day. Some people say
> thanks, some ask questions, and some are really angry. The angry ones should reach a real person first.
> Our app helps with that. It reads a support conversation and tells you the **tone of the customer's last
> message**.
>
> Our data comes from a public Kaggle dataset called **Customer Support on Twitter**. It has around
> **2.8 million tweets** between customers and the support teams of **108 companies**, from the end of 2017.
>
> Why this one? First, it's real. Real customers, real problems. Second, every tweet says which tweet it
> replies to, so we could rebuild **whole conversations**. That matters, because "thanks a lot" can be
> real thanks or sarcasm, and only the earlier messages tell you which. And third, it's free to use for
> school projects like ours.

## 1:00 – 1:40 · From 2.8 million tweets to 506 labeled conversations

**Show: in the Dataset tab, pick Split = Test, then click a row to read it.**

> We kept only **Amazon's support account**, cleaned the text, and kept real back-and-forth chats. That
> left about **25,000 conversations**. **Seven of us annotated** them using rules we wrote, and we ended up
> with **506 labeled conversations**, split into train, validation and test. All of it is inside this app.

## 1:40 – 2:15 · Why this is hard

**Show: stay on the Dataset tab, point at the Frustrated row (43%).**

> And honestly, this task is hard. Even for people. When we labeled the same messages, we only agreed
> **moderately**. Why? The tones overlap. Where does "frustrated" end and "escalating" start? People use
> sarcasm. A polite "thank you" might not mean they're happy. Messages are short. And almost half the data
> is "Frustrated", so we use **macro F1**, which treats all five tones equally. That way a model can't
> win by just saying "Frustrated" every time.

## 2:15 – 3:05 · The model, and why we didn't use the Claude API

**Show: Models & leaderboard tab.**

> Here are all the models scored on our test set, best first.
>
> Our model is based on **Khurram's idea**. He took a RoBERTa model already trained on tweets and fine-tuned
> it on our conversations, giving it the last message plus the earlier chat. We used his recipe, trained on
> train and validation data, and got about **0.46**, basically tied with his.
>
> Now, see Claude at the top, with 0.54? So why didn't we use it? Two reasons.
> **One, money.** Every message would be a paid API call, with a long prompt full of our labeling rules.
> **Two, speed.** Claude takes over two seconds per message, ours under half a second. And when we chose,
> ours actually scored better on validation data.

## 3:05 – 4:00 · Try it, and see why it says what it says

**Show: Try it tab. Click the first example, then Classify tone.**

> Okay, let's try it! This customer's headphones came broken, and now the new pair has arrived.
> The model says **Appreciative**, and it's really sure: about 90%.

**Click: the last example ("Thanks Amazon... great job losing my package again"), then Classify tone.**

> Now a tricky one. It's sarcastic, and we wrote it ourselves to test the model. Look at the box under the
> answer. Without the earlier chat, the model says **Escalatory**. With the chat, it says **Frustrated**.
> So the context actually changes its mind.

**Click: 🔍 Why this label? Explain it word by word.**

> And this shows which words pushed the answer. We delete one word at a time and ask the model again. If the
> score drops, that word mattered. Here it's **"losing"**. And when the model isn't sure, the page tells you
> that honestly.

## 4:00 – 4:30 · What it can't do, and wrap-up

**Show: Limitations tab.**

> It's not perfect. It's right on about **45 out of 101** test conversations. It learned from about 400
> conversations, one company, back in 2017. And most test messages had only one annotator, so some
> "mistakes" might be ours.
>
> So: real public data, seven annotators, and a small free model. The whole app,
> model and data included, fits in one Docker image and doesn't even need the internet.
> Thanks! Happy to take questions.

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
| Claude | 0.541 on test but 0.472 on validation (ours 0.503); paid per message, about 2.3 s each |
| "Always say Frustrated" | 43% accuracy but only 0.12 macro F1 |
| How fast is ours? | about 0.09 s per message on a laptop CPU, about 0.4 s on Cloud Run |
