# ConvoSense: 5-minute live demo script

All examples are real items from the held-out test set. Predictions below were checked on 2026-12-07 with the
fine-tuned Twitter-RoBERTa (`Lucifix/convosense-tone-roberta`) that `ui_redesign/app.py` loads (full test set: macro F1 0.46,
accuracy 45%, about 0.4 s per prediction on the Cloud Run CPU).

## Run it

Locally, from the repository root: `python ui_redesign/app.py`, then open http://localhost:7860.

With Docker (the same image you deploy), from the repository root:

```bash
docker build -f ui_redesign/Dockerfile -t convosense-ui .
docker run -p 7860:7860 convosense-ui
```

The image holds everything: the model weights, `ui_redesign/dataset/` (train, validation and test, with labels)
and the leaderboard results. It makes no network calls at runtime, so it behaves the same on a laptop and on
Cloud Run (which passes the port in `$PORT`; the app reads it).

## Before you present (10 minutes before)

1. Open the app and press **Classify tone** once to check it answers. One server instance is kept running, so there is normally no start-up wait.
2. Open the **Demo tour** tab in one browser tab and **Try it** in a second.
3. Zoom the browser to 125–150% so the back row can read the result card.
4. Have a screen recording of the tour as a backup in case the Wi-Fi fails.

## Run of show

| Time | Tab | What to do | What to say |
|---|---|---|---|
| 0:00–0:30 | Header | Point at the five tone chips. | "Support teams get thousands of tweets. ConvoSense reads the conversation and tells you the tone of the customer's **last** message, so the angry ones reach a human first. 506 AmazonHelp conversations, labeled by 7 annotators." |
| 0:30–2:00 | How it works | Show the candidate table and the confidence table. | Which approach you chose and why (score **and** speed/cost on a CPU). "Macro F1 counts each tone equally." Credit the classmate whose idea you used. |
| 2:00–2:30 | Demo tour → 1 | Run step 1. | "The customer started angry, but the last message is grateful: Appreciative, 88%, matches our annotators." |
| 2:30–2:50 | Demo tour → 3 | Run step 3. | "This is the one a support team cares about: refusing the form, 'sick and tired'. Escalatory." |
| 2:50–3:40 | Demo tour → 4, then **Why this label?** | Run step 4. Point at the red ✗ box. Then open **Why this label?**, open the **Demo-tour conversations** section and click the "Ok. Thanks…" row (the section closes and the page scrolls to the form), then press **Explain**: the summary says one word decides it, "Thanks" (Appreciative 63% → 22% without it, and the answer becomes Help-seeking). | "Here it's wrong: Appreciative, 63%. But the customer is clearly still asking for help ('It would be great if you could help me with customer care detail'), so our label is Help-seeking. One word, 'Thanks', flips it. Our guidelines warn about this trap: a polite thanks is a courtesy, not appreciation." |
| 3:40–4:20 | Demo tour → 5 | Run step 5. | "All seven annotators labeled this one, and five said Frustrated. The model says Escalatory, but only just: 45% against 36%. 'I have explained enough and it's you who'll tell me' sounds like a demand. Frustrated vs Escalatory is the boundary people disagree on most (alpha 0.43): even here, one of the seven said Escalatory. Frustrated is also the model's weakest tone: 11 of 43." |
| 4:20–4:45 | Try it | Open **Examples from our test set** and click the last row, `Still no contact.. Great job!` (a real test message). The section closes and the page scrolls to the conversation preview; press **Classify tone** just above it. | Sarcasm: it says Frustrated at only 34%, flagged **Low** confidence. Point at the **with vs without context** box: from the message alone it says Appreciative (87%), because of "Great job!"; the earlier turns ("thank you so much for non delivery… Kudos") show it is sarcastic. "Context matters, and low confidence means treat it as a toss-up: the UI tells you both." |
| 4:45–5:00 | Footer | Click **Use via API**. | "Every button is an API; the Python snippet is in our README. Link is in #apps, up for 48 hours." |

## Extra examples if you have time or get questions

| Input (last message) | Expected | Why it's interesting |
|---|---|---|
| `What is 2nd Generation? I have Amazon Echo from US ? Not the Echo Dot.` (tour step 2) | Help-seeking, 60% | Correct but medium confidence; Neutral is runner-up |
| `It’s been a daily charge` (Try it → Examples from our test set, row 3) | Neutral, 37% | Without the earlier turns it says Frustrated; with them, Neutral (the customer is answering the agent's question) |
| `Already did but no reply , I feel like sacked from Amazon. And cheated though…` (Try it → Examples from our test set, row 5) | Escalatory, 63% | Accuses Amazon of cheating and demands someone listen |
| `Okay 😮... But hey.. thanks for your ears 🙄` (Try it → Demo section, last row) | Appreciative, 82%: **wrong** | Sarcasm the model misses: the agent has just refused a replacement. On **Why this label?**, "thanks" alone decides it (82% → 26% without it). Our guidelines say sarcastic thanks is a complaint, not appreciation |
| Empty message | Friendly error | Shows input validation (graded requirement) |
| A pasted paragraph over 2,000 characters | Friendly error | Shows long-input handling |

## If someone asks "why is the score only 0.46?"

Humans only agreed moderately with each other (Krippendorff's alpha 0.43), the training set is 302 conversations,
and Frustrated vs Escalatory vs Help-seeking are fuzzy boundaries. The model is strong on the clear-cut tones
(Appreciative 11/11, Escalatory 9/12) and weak on the fuzzy ones (Frustrated 11/43, Neutral 3/16).
