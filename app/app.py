"""ConvoSense: customer tone classifier (Gradio app).

Paste the customer's last message from an Amazon support conversation on
Twitter (and, optionally, the earlier turns). The app returns one of five
tones with the model's confidence.

The model is loaded from the Hugging Face Hub (``MODEL_ID`` environment
variable, default ``Lucifix/convosense-tone-roberta``). Set ``MODEL_ID`` to a
local folder to use a model you trained yourself.

Run locally::

    pip install -r requirements.txt
    python app.py
"""

from __future__ import annotations

import os
import unicodedata

import gradio as gr

from convosense_tone import LABELS, ToneClassifier

MODEL_ID = os.environ.get("MODEL_ID", "Lucifix/convosense-tone-roberta")
MAX_MESSAGE_CHARS = 2000      # longest last message in the dataset is about 2,200 characters
MAX_CONTEXT_CHARS = 20000     # anything longer is not a Twitter conversation
LOW_CONFIDENCE = 0.5

TONE_HELP = {
    LABELS[0]: "the customer sounds pleased, grateful or full of praise.",
    LABELS[1]: "the customer states facts or answers a question, with no visible emotion.",
    LABELS[2]: "the customer calmly asks a question or asks for help.",
    LABELS[3]: "the customer is unhappy or critical, but is not making demands or threats.",
    LABELS[4]: "the customer demands action, threatens, accuses, or is clearly getting angrier.",
}

EXAMPLES = [
    [
        "[customer] - Thank you!! You guys are the best, the replacement arrived this morning",
        "[customer] - My headphones arrived broken | [agent] - Sorry about that! I've sent a free replacement, it should arrive tomorrow.",
    ],
    [
        "[customer] - How do I change the delivery address on an order that has already shipped?",
        "",
    ],
    [
        "[customer] - This is the third time my package is 'out for delivery' and never shows up. Still waiting.",
        "[customer] - Where is my package? | [agent] - Sorry for the delay! It's out for delivery today.",
    ],
    [
        "[customer] - I want a manager NOW. Refund me today or I'm cancelling Prime and reporting this as fraud.",
        "[customer] - I was charged twice for one order | [agent] - Please contact us here: [link] | [customer] - I did, nobody answered",
    ],
    [
        "[customer] - Thanks Amazon... great job losing my package again",
        "[customer] - My order says delivered but it's not here | [agent] - Please wait 36 hours, it can show up later.",
    ],
]

_classifier: ToneClassifier | None = None


def has_words_or_emoji(text: str) -> bool:
    """True if the text has at least one letter or emoji (something with a tone)."""
    return any(ch.isalpha() or unicodedata.category(ch) == "So" for ch in text)


def get_classifier() -> ToneClassifier:
    """Load the model once, on the first request."""
    global _classifier
    if _classifier is None:
        _classifier = ToneClassifier(MODEL_ID)
    return _classifier


def classify(last_message, context=""):
    """Predict the tone of the customer's last message.

    Returns the five tone probabilities (for the label display) and a short
    explanation in Markdown.
    """
    if last_message is None or not isinstance(last_message, str):
        raise gr.Error("Please enter the customer's last message as text.")
    if context is None:
        context = ""
    if not isinstance(context, str):
        raise gr.Error("The earlier conversation must be text (or left empty).")
    last_message, context = last_message.strip(), context.strip()
    if not last_message:
        raise gr.Error("The customer's last message is empty. Paste the message you want to classify.")
    if not has_words_or_emoji(last_message):
        raise gr.Error(
            "The last message has no words or emoji, only numbers or punctuation, so there is no tone to judge. "
            "Paste the text the customer wrote."
        )
    if len(last_message) > MAX_MESSAGE_CHARS:
        raise gr.Error(
            f"The last message is {len(last_message):,} characters long. Please paste at most "
            f"{MAX_MESSAGE_CHARS:,} characters: only the customer's final message, not the whole conversation."
        )
    if len(context) > MAX_CONTEXT_CHARS:
        raise gr.Error(
            f"The earlier conversation is {len(context):,} characters long (limit {MAX_CONTEXT_CHARS:,}). "
            "Paste only the last few turns."
        )

    result = get_classifier().predict(last_message, context)
    ranked = sorted(result.probabilities.items(), key=lambda kv: kv[1], reverse=True)
    lines = [
        f"**Predicted tone: {result.label}** ({result.confidence:.0%} confidence)",
        "",
        f"This means {TONE_HELP[result.label]}",
    ]
    if result.confidence < LOW_CONFIDENCE:
        lines += [
            "",
            f"The model is unsure. Its second choice is **{ranked[1][0]}** ({ranked[1][1]:.0%}). "
            "Messages like this are often ones that human annotators disagreed on too.",
        ]
    if not context:
        lines += ["", "_Tip: adding the earlier conversation helps with short replies and sarcasm._"]
    lines += ["", f"_Prediction took {result.seconds:.2f} s on CPU._"]
    return result.probabilities, "\n".join(lines)


DESCRIPTION = """
**What it does.** ConvoSense reads a customer-support conversation from Twitter and labels the **tone of the
customer's last message** as one of five tones: appreciative, neutral, help-seeking, frustrated, or escalatory.
It was trained on 405 AmazonHelp conversations labeled by seven student annotators (ARI 410/510, UM-Flint, Team 9).

**How to use it.** Paste the customer's final message. Optionally, paste the earlier turns as context,
one turn after another, for example `[customer] - ... | [agent] - ...`. Or click an example below.

**How to read the confidence.** The bars show the model's probability for each tone. On our held-out test
conversations, predictions above 80% confidence were right about 3 times out of 4, and predictions below 50%
were right only about 1 time in 3. Below 50%, treat the answer as a guess between the top two tones. The model only judges the customer's tone, not the agent's and not whether the problem was solved.
Conversations can contain offensive language written by real customers.
"""

with gr.Blocks(title="ConvoSense: customer tone classifier") as demo:
    gr.Markdown("# ConvoSense: customer tone in support conversations")
    gr.Markdown(DESCRIPTION)
    with gr.Row():
        with gr.Column():
            last_box = gr.Textbox(
                label="Customer's last message (required)", lines=3, max_lines=10,
                placeholder="e.g. Still no refund after two weeks. This is ridiculous.",
            )
            context_box = gr.Textbox(
                label="Earlier conversation (optional context)", lines=5, max_lines=15,
                placeholder="[customer] - My order never arrived | [agent] - Sorry! Please DM us your order number.",
            )
            with gr.Row():
                clear_btn = gr.ClearButton([last_box, context_box])
                submit_btn = gr.Button("Classify tone", variant="primary")
        with gr.Column():
            label_out = gr.Label(label="Tone probabilities", num_top_classes=5)
            explain_out = gr.Markdown()
    gr.Examples(examples=EXAMPLES, inputs=[last_box, context_box], label="Examples (click one, then Classify tone)")
    submit_btn.click(classify, inputs=[last_box, context_box], outputs=[label_out, explain_out], api_name="classify")
    last_box.submit(classify, inputs=[last_box, context_box], outputs=[label_out, explain_out], api_name=False)
    clear_btn.add([label_out, explain_out])

if __name__ == "__main__":
    # Load the model and run one prediction before accepting requests, so no visitor waits for it.
    get_classifier().predict("Thanks for the quick help!", "")
    demo.launch()
