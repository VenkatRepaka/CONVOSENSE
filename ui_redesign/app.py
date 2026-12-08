"""ConvoSense UI redesign (Gradio 6).

Seven tabs:
  1. Try it               - chat-style preview of the conversation, a result card with a
                            plain-language confidence band, and per-tone probability bars.
  2. Why this label?      - which words and turns move the score (delete one at a time).
  3. Demo tour            - five curated test-set conversations (3 correct, 2 mistakes),
                            each showing the annotators' label next to the live prediction.
  4. Dataset              - browse train / validation / test, with the model's test answers.
  5. Models & leaderboard - the deployed model, the candidate comparison, every competition run.
  6. How it works         - pipeline, the five tones, how to read the confidence, the API.
  7. Limitations          - per-tone recall on the test set and known failure patterns.

The model runs in this process. It is the fine-tuned Twitter-RoBERTa defined in
``app/convosense_tone.py`` (the same input formatting the model was trained with),
loaded from the Hugging Face Hub: ``MODEL_ID`` environment variable, default
``Lucifix/convosense-tone-roberta``. Set ``MODEL_ID`` to a local folder to use a
model you trained yourself.

Run from the repository root (the model, about 500 MB, downloads on first start):

    pip install -r ui_redesign/requirements.txt
    python ui_redesign/app.py
"""

from __future__ import annotations

import csv
import html
import math
import re
import os
import sys
import time
import unicodedata
from pathlib import Path

import gradio as gr

# Reuse the model code in app/ so the UI formats input exactly as in training.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "app"))
from convosense_tone import LABELS, ToneClassifier, split_context, strip_prefix  # noqa: E402

MODEL_ID = os.environ.get("MODEL_ID", "Lucifix/convosense-tone-roberta")
# Leaderboard and candidate comparison written by src/phase3/ (committed in the repository).
RESULTS_DIR = Path(__file__).resolve().parent.parent / "outputs" / "phase3"
# The competition data (train / validation / test, with labels) as published on the Hugging Face Hub.
DATASET_ID = os.environ.get("DATASET_ID", "Lucifix/convosense-customer-tone")
# A copy of those three files ships with the app, so it needs no download and runs the same everywhere.
DATA_DIR = Path(os.environ.get("DATA_DIR", Path(__file__).resolve().parent / "dataset"))
MAX_CHARS = 2000  # longer input gets a helpful error, not a crash
# Public address of the deployed app, shown in the API example (override with APP_URL when hosting elsewhere).
APP_URL = os.environ.get("APP_URL", "https://convosense-tone-404093821594.us-central1.run.app/")
# Code repository, linked from the page header.
REPO_URL = os.environ.get("REPO_URL", "https://github.com/VenkatRepaka/CONVOSENSE")

# Tone metadata: short name, colour, emoji, one-line meaning for non-experts.
TONES = {
    "Appreciative or positive": ("Appreciative", "#16a34a", "🙂", "Clearly pleased: gratitude, praise or satisfaction. A polite 'thanks' alone is Neutral."),
    "Neutral or informational": ("Neutral", "#64748b", "😐", "States facts or answers the agent, with no visible emotion and no request."),
    "Help-seeking or asking a question": ("Help-seeking", "#2563eb", "🙋", "Calmly asks a question or asks for help, without blaming anyone."),
    "Frustrated or complaining": ("Frustrated", "#ea580c", "😤", "Unhappy or critical (venting), but not demanding action or threatening."),
    "Escalatory or requesting immediate resolution": ("Escalatory", "#dc2626", "🚨", "Demands action now, threatens consequences (cancel, sue, switch), or accuses the company."),
}
assert set(TONES) == set(LABELS), "tone names must match the model's labels in app/convosense_tone.py"

# Numbers below were measured on 2026-12-07 by running this model on the full
# 101-item test set (context split with convosense_tone.split_context).
# Update them if the model changes.
LIVE_MACRO_F1 = 0.461
LIVE_ACCURACY = 0.446
RECALL = {  # correct / total on the test set, by annotator (gold) label
    "Appreciative or positive": (11, 11),
    "Escalatory or requesting immediate resolution": (9, 12),
    "Help-seeking or asking a question": (11, 19),
    "Frustrated or complaining": (11, 43),
    "Neutral or informational": (3, 16),
}

# Demo tour: real test-set items, with the earlier turns shortened. "gold" is the label in the dataset
# (one annotator for steps 1, 3 and 4; a weighted vote of seven annotators for steps 2 and 5).
TOUR = [
    {
        "title": "1 · A clear thank-you",
        "kind": "correct",
        "context": "[customer] - I bought 'Battlefield 4' and nowhere in the description was it mentioned that it requires an Xbox 360 hard drive. This product isn't returnable !! | [agent] - That's strange. Please report this to our support team here: [link]. We will assist you further. | [customer] - Sure, shall do so, thanks ! | [agent] - You're welcome, let us know how it goes.",
        "last": "Just spoke and it got resolved in a minute !! Thanks alot",
        "gold": "Appreciative or positive",
        "talk": "Start easy. The customer started annoyed (non-returnable product) but the LAST message is grateful. The model judges only the last message, using the earlier turns as context.",
    },
    {
        "title": "2 · A real question",
        "kind": "correct",
        "context": "[customer] - Will echo devices bought from US work in India, as ECHO has already been launched here ? | [agent] - The second generation echo will work in India. | [agent] - Please connect with us here: [link] over phone so we could explain you the difference.",
        "last": "What is 2nd Generation? I have Amazon Echo from US ? Not the Echo Dot.",
        "gold": "Help-seeking or asking a question",
        "talk": "Confusion, but no anger: a calm follow-up question. Note the confidence is moderate (~60%), and Neutral is the runner-up. That is honest: the two are close.",
    },
    {
        "title": "3 · Escalation",
        "kind": "correct",
        "context": "[customer] - pls look into this asap [link] | [agent] - I'd like to understand this better. Please fill this form: [link] and I'll contact you at the earliest. | [agent] - I understand you're upset due to the issue. However, we'll not be able to access your account via Twitter.",
        "last": "I don't have time to fill any of your forms. I am sick and tired of you",
        "gold": "Escalatory or requesting immediate resolution",
        "talk": "This is the case a support team cares about most: the customer refuses the process and is fed up. Escalatory messages are the ones you would route to a human first.",
    },
    {
        "title": "4 · Mistake: the 'thanks' trap",
        "kind": "mistake",
        "context": "[customer] - Hey bought house of marley earphone on 30th may. One of the earpiece is stopped working. What to do?? Pl. Help | [agent] - Sorry to know about the trouble with the order. As the return window has expired, (1/2) | [agent] - kindly get in touch with the manufacturer and claim the warranty. Appreciate your understanding. (2/2)",
        "last": "Ok. Thanks It would be great if you could help me with customer care detail",
        "gold": "Help-seeking or asking a question",
        "talk": "Compare with step 1: both messages say thanks, but here the customer is still asking for help (\"It would be great if you could help me with customer care detail\"), so our label is Help-seeking. The model says Appreciative because of one word: on the Why this label? tab, deleting \"Thanks\" drops Appreciative from 63% to 22% and the answer becomes Help-seeking. In our training data, messages with \"thank\" are labeled Appreciative more than any other tone, so the model learned \"thanks\" as a strong happy cue and misses the request that follows it. Our guidelines warn about this trap: a polite thanks is a courtesy, not appreciation.",
    },
    {
        "title": "5 · Mistake: Frustrated vs Escalatory",
        "kind": "mistake",
        "context": "[customer] - Bought a Mobile from Amazon but the product is not genuine. Nowhere to complaint. | [agent] - That's odd! Could you let me know what went wrong?",
        "last": "the service center confirmed the product is not genuine. I believe I have explained enough and its you who'll tell me wht went wrong",
        "gold": "Frustrated or complaining",
        "talk": "All seven annotators labeled this one, and five of them said Frustrated: the customer is fed up, but not demanding or threatening. The model says Escalatory, but only just (45% against 36% for Frustrated): \"I have explained enough and it's you who'll tell me\" sounds like a demand. Frustrated vs Escalatory is the boundary our annotators disagreed on most (overall agreement: alpha = 0.43), and even here one of the seven said Escalatory. Frustrated is also the model's weakest tone: it catches only 11 of 43.",
    },
]

# ---------------------------------------------------------------- model access

_classifier: ToneClassifier | None = None


def get_classifier() -> ToneClassifier:
    """Load the model once (on startup, see __main__)."""
    global _classifier
    if _classifier is None:
        _classifier = ToneClassifier(MODEL_ID)
    return _classifier


def predict_proba(last_message: str, context: str) -> dict[str, float]:
    """Return {tone_name: probability} for the customer's last message."""
    return get_classifier().predict(last_message, context).probabilities


# ---------------------------------------------------------------- rendering


def _turns(text: str) -> list[tuple[str, str]]:
    """Split "[customer] - ... | [agent] - ..." into (role, text) pairs."""
    turns = []
    for chunk in (text or "").split("|"):
        chunk = chunk.strip()
        if not chunk:
            continue
        role, _, body = chunk.partition(" - ")
        role = role.strip("[] ").lower()
        if role not in ("customer", "agent"):
            role, body = "customer", chunk
        turns.append((role, body.strip()))
    return turns


def _bubbles(turns: list[tuple[str, str]], extra: str = "") -> list[str]:
    return [
        f'<div class="cs-turn cs-{r}{extra}"><span class="cs-who">{"Customer" if r == "customer" else "@AmazonHelp"}</span>'
        f"<div class='cs-bubble'>{html.escape(t)}</div></div>"
        for r, t in turns
    ]


def chat_html(context: str, last: str, after: str = "") -> str:
    """Render the conversation as chat bubbles; the message being classified is highlighted.

    ``after`` holds turns that came after that message (the Dataset tab shows the whole thread); they are
    dimmed, because the model never reads them.
    """
    rows = _bubbles(_turns(context))
    if last and last.strip():
        rows.append(
            '<div class="cs-turn cs-customer cs-target"><span class="cs-who">Customer · message being classified</span>'
            f"<div class='cs-bubble'>{html.escape(last.strip())}</div></div>"
        )
    later = _turns(after)
    if later:
        rows.append('<div class="cs-after-note">Later in the thread (the model does not read these)</div>')
        rows += _bubbles(later, " cs-after")
    if not rows:
        return '<div class="cs-empty">The conversation preview appears here as you type.</div>'
    return f'<div class="cs-chat">{"".join(rows)}</div>'


def band(conf: float) -> tuple[str, str]:
    if conf >= 0.8:
        return "High", "Right about 3 times in 4 on our test set."
    if conf >= 0.5:
        return "Medium", "Right about half the time on our test set: check the runner-up tone."
    return "Low", "Right only about 1 time in 3. Treat it as a toss-up between the top two."


def result_html(probs: dict[str, float], seconds: float, gold: str | None = None) -> str:
    ranked = sorted(probs.items(), key=lambda kv: kv[1], reverse=True)
    top, conf = ranked[0]
    short, colour, emoji, meaning = TONES.get(top, (top, "#334155", "", ""))
    level, advice = band(conf)
    runner = TONES.get(ranked[1][0], (ranked[1][0],))[0]
    verdict = ""
    if gold:
        ok = gold == top
        gshort = TONES.get(gold, (gold,))[0]
        verdict = (
            f'<div class="cs-verdict {"ok" if ok else "bad"}">'
            f'{"✓ Matches" if ok else "✗ Differs from"} our annotators\' label: <b>{gshort}</b></div>'
        )
    return f"""
<div class="cs-card" style="--tone:{colour}">
  <div class="cs-kicker">Predicted tone of the last customer message</div>
  <div class="cs-tone">{emoji} {short}</div>
  <div class="cs-meaning">{meaning}</div>
  <div class="cs-meter"><div style="width:{conf*100:.0f}%"></div></div>
  <div class="cs-conf"><b>{conf*100:.0f}% confidence · {level}.</b> {advice}
    Runner-up: {runner} ({ranked[1][1]*100:.0f}%).</div>
  {verdict}
  <div class="cs-time">Answered in {seconds:.2f} s on a CPU.</div>
</div>"""


def message_html(text: str, kind: str = "info") -> str:
    return f'<div class="cs-card cs-msg cs-{kind}">{text}</div>'


EMPTY_RESULT = message_html("Paste a customer message on the left, or pick an example, then press <b>Classify tone</b>.")

# ---------------------------------------------------------------- handlers


def classify(last: str, context: str, gold: str | None = None):
    last = strip_prefix(last or "")
    context = (context or "").strip()
    if not last:
        return message_html("Please enter the customer's last message. It is the only required field.", "warn"), None
    if len(last) + len(context) > MAX_CHARS:
        return message_html(
            f"That is {len(last) + len(context):,} characters. The model was trained on short tweets; "
            f"please keep the message and context under {MAX_CHARS:,} characters (trim the oldest turns first).",
            "warn",
        ), None
    if not any(ch.isalpha() or unicodedata.category(ch) == "So" for ch in last):
        return message_html("The message has no words or emoji, so there is no tone to judge. Please paste the text the customer wrote.", "warn"), None
    try:
        t0 = time.perf_counter()
        probs = predict_proba(last, context)
        dt = time.perf_counter() - t0
    except Exception as exc:  # model failure: show it, never crash the UI
        return message_html(f"The model could not process this input ({type(exc).__name__}). Please try a shorter or different message.", "warn"), None
    label_vals = {TONES.get(k, (k,))[0]: v for k, v in probs.items()}
    return result_html(probs, dt, gold), label_vals


def context_compare_html(last: str, context: str) -> str:
    """Predict with and without the earlier conversation and show what the context changed."""
    last, context = strip_prefix(last or ""), (context or "").strip()
    if not context:
        return message_html("Add the <b>earlier conversation</b> to see whether context changes the answer.")
    try:
        with_ctx, without = predict_proba(last, context), predict_proba(last, "")
    except Exception as exc:
        return message_html(f"Could not run the comparison ({type(exc).__name__}).", "warn")
    top_w, top_wo = max(with_ctx, key=with_ctx.get), max(without, key=without.get)
    short = lambda t: f"{TONES[t][2]} {TONES[t][0]}"  # noqa: E731
    if top_w != top_wo:
        headline = (f"<b>Context changed the answer:</b> {short(top_wo)} ({without[top_wo]:.0%}) without it → "
                    f"<b>{short(top_w)}</b> ({with_ctx[top_w]:.0%}) with it.")
        cls = "bad"
    else:
        delta = with_ctx[top_w] - without[top_w]
        moved = "raised" if delta > 0.02 else "lowered" if delta < -0.02 else "barely changed"
        headline = (f"<b>Same answer either way:</b> {short(top_w)}. Context {moved} its confidence "
                    f"({without[top_w]:.0%} → {with_ctx[top_w]:.0%}).")
        cls = "ok"
    rows = ""
    for tone in sorted(LABELS, key=lambda t: with_ctx[t], reverse=True):
        colour = TONES[tone][1]
        d = with_ctx[tone] - without[tone]
        sign = f"+{d:.0%}" if d > 0.005 else (f"{d:.0%}" if d < -0.005 else "0%")
        rows += (f"<tr><td style='white-space:nowrap'>{short(tone)}</td>"
                 f"<td>{without[tone]:.0%}</td>"
                 f"<td><div class='cs-bar'><div style='width:{with_ctx[tone]*100:.0f}%;background:{colour}'></div></div>"
                 f"{with_ctx[tone]:.0%}</td><td class='cs-dim'>{sign}</td></tr>")
    return (f'<div class="cs-card"><div class="cs-kicker">With vs without the earlier conversation</div>'
            f'<div class="cs-verdict {cls}" style="font-weight:400">{headline}</div>'
            f'<table class="cs-table"><tr><th>Tone</th><th>Last message only</th><th>With context</th><th>Change</th></tr>'
            f"{rows}</table></div>")


def try_classify(last: str, context: str):
    card, bars = classify(last, context)
    compare = context_compare_html(last, context) if bars is not None else ""
    return card, bars, compare


def load_tour(idx: int):
    step = TOUR[idx]
    badge = "Model gets this right" if step["kind"] == "correct" else "Known mistake"
    notes = f'<div class="cs-notes"><span class="cs-pill {step["kind"]}">{badge}</span><p>{html.escape(step["talk"])}</p></div>'
    return (
        idx,
        f"### {step['title']}",
        chat_html(step["context"], step["last"]),
        message_html("Press <b>Run the model</b> to see the live prediction."),
        None,
        notes,
    )


def run_tour(idx: int):
    s = TOUR[idx]
    return classify(s["last"], s["context"], s["gold"])


# ---------------------------------------------------------------- dataset explorer

SPLITS = {"Train": "train", "Validation": "validation", "Test": "test"}
ALL_TONES = "All tones"
RESULT_FILTERS = ["All", "Model correct", "Model wrong"]
_splits: dict[str, list[dict]] = {}
_test_preds: dict[str, tuple[str, float]] | None = None


def load_split(split: str) -> list[dict]:
    """Read one split once (the bundled copy, else the Hub) and keep it in memory."""
    if split not in _splits:
        path = DATA_DIR / f"{split}.csv"
        if not path.exists():
            from huggingface_hub import hf_hub_download

            path = hf_hub_download(DATASET_ID, f"{split}.csv", repo_type="dataset")
        with open(path, encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
        for r in rows:
            r["context"] = split_context(r["conversation"], r["last_customer_message"])
        _splits[split] = rows
    return _splits[split]


# The model's answers on the test set, saved once (the Docker build creates it), because running
# 101 conversations takes about 30 s on a small CPU. Rebuilt if the model changes.
TEST_PREDS_FILE = DATA_DIR / "test_predictions.csv"


def test_predictions() -> dict[str, tuple[str, float]]:
    """The model's {id: (tone, confidence)} on the whole test split: from the saved file, else computed once."""
    global _test_preds
    if _test_preds is None:
        try:
            with open(TEST_PREDS_FILE, encoding="utf-8", newline="") as f:
                saved = [r for r in csv.DictReader(f) if r["model_id"] == MODEL_ID]
            if saved and len(saved) == len(load_split("test")):
                _test_preds = {r["id"]: (r["tone"], float(r["confidence"])) for r in saved}
                return _test_preds
        except (OSError, KeyError, ValueError):
            pass
        rows = load_split("test")
        probs = get_classifier().predict_proba(
            [r["last_customer_message"] for r in rows], [r["context"] for r in rows]
        )
        _test_preds = {r["id"]: (LABELS[int(p.argmax())], float(p.max())) for r, p in zip(rows, probs)}
        try:
            with open(TEST_PREDS_FILE, "w", encoding="utf-8", newline="") as f:
                w = csv.writer(f)
                w.writerow(["id", "tone", "confidence", "model_id"])
                w.writerows([i, t, f"{c:.6f}", MODEL_ID] for i, (t, c) in _test_preds.items())
        except OSError:
            pass  # read-only disk: keep the answers in memory only
    return _test_preds


def overview_html() -> str:
    """Tone counts per split, with a bar per cell."""
    try:
        data = {name: load_split(split) for name, split in SPLITS.items()}
    except Exception as exc:  # Hub unreachable: say so instead of crashing
        return message_html(f"Could not download the dataset from the Hugging Face Hub ({type(exc).__name__}).", "warn")
    head = "".join(f"<th>{n} ({len(rows)})</th>" for n, rows in data.items())
    body = ""
    for tone in LABELS:
        short, colour, emoji, _ = TONES[tone]
        cells = ""
        for rows in data.values():
            n = sum(r["tone"] == tone for r in rows)
            share = n / len(rows)
            cells += (f'<td><div class="cs-bar"><div style="width:{share*100:.0f}%;background:{colour}"></div></div>'
                      f"{n} <span class='cs-dim'>({share:.0%})</span></td>")
        body += f"<tr><td>{emoji} {short}</td>{cells}</tr>"
    total = sum(len(r) for r in data.values())
    return (f'<div class="cs-card"><b>{total} AmazonHelp conversations</b>, each labeled by our annotators '
            f'(one annotator for most; a weighted vote for the 30 that every annotator labeled). Source: <code>{DATASET_ID}</code> on the Hugging Face Hub (a copy ships with this app), the same conversations as the Kaggle competition.'
            f'<table class="cs-table"><tr><th>Tone</th>{head}</tr>{body}</table></div>')


def browse(split_name: str, tone: str, query: str, result: str):
    """Rows of the chosen split that match the filters, for the table."""
    split = SPLITS[split_name]
    try:
        rows = load_split(split)
    except Exception as exc:
        return gr.update(value=[]), message_html(f"Could not download the dataset ({type(exc).__name__}).", "warn")
    preds = test_predictions() if split == "test" else {}
    query = (query or "").strip().lower()
    table = []
    for r in rows:
        if tone != ALL_TONES and r["tone"] != tone:
            continue
        if query and query not in r["conversation"].lower():
            continue
        row = [r["id"], TONES[r["tone"]][0], strip_prefix(r["last_customer_message"])[:160]]
        if preds:
            pred, conf = preds[r["id"]]
            ok = pred == r["tone"]
            if (result == "Model correct" and not ok) or (result == "Model wrong" and ok):
                continue
            row += [TONES[pred][0], f"{conf:.0%}", "✓" if ok else "✗"]
        table.append(row)
    headers = ["id", "Annotators", "Customer's last message"]
    if preds:
        headers += ["Model", "Conf.", "Match"]
        right = sum(p[0] == r["tone"] for r in rows for p in [preds[r["id"]]])
        note = (f"Showing {len(table)} of {len(rows)} test conversations. "
                f"The model agrees with the annotators on {right} of {len(rows)}. Click a row to read it.")
    else:
        note = (f"Showing {len(table)} of {len(rows)} {split_name.lower()} conversations. Click a row to read it. "
                "The deployed model was trained on train + validation, so model results are shown for the test split only.")
    widths = ["11%", "15%", "43%", "14%", "9%", "8%"] if preds else ["12%", "18%", "70%"]
    return gr.update(value=table, headers=headers, column_widths=widths), note


def show_row(split_name: str, evt: gr.SelectData):
    """Show the clicked conversation and remember it for 'Open in Try it'."""
    row_id = str(evt.row_value[0])
    r = next(x for x in load_split(SPLITS[split_name]) if x["id"] == row_id)
    short, colour, emoji, meaning = TONES[r["tone"]]
    head = (f'<div class="cs-card" style="--tone:{colour}"><div class="cs-kicker">{split_name} · id {row_id} · '
            f'annotators\' label</div><div class="cs-tone" style="font-size:24px">{emoji} {short}</div>'
            f'<div class="cs-meaning">{meaning}</div></div>')
    last = strip_prefix(r["last_customer_message"])
    # Show the whole thread: the turns before the classified message, the message, and any replies after it.
    conversation, full_last = r["conversation"], r["last_customer_message"].strip()
    pos = conversation.rfind(full_last)
    before = conversation[:pos].strip().rstrip("|") if pos >= 0 else r["context"]
    after = conversation[pos + len(full_last):].strip().lstrip("|") if pos >= 0 else ""
    return head + chat_html(before, last, after), (last, r["context"]), gr.update(interactive=True)


def open_in_try(picked):
    if not picked:
        return gr.update(), gr.update(), gr.update()
    return picked[0], picked[1], gr.Tabs(selected="try")


# ---------------------------------------------------------------- models & leaderboard


REPO_URL = "https://github.com/VenkatRepaka/CONVOSENSE"
CODE_LINKS_FILE = Path(__file__).resolve().parent / "participant_code_links.csv"


def code_links() -> dict[tuple[str, str], tuple[str, str]]:
    """{(participant, run_id): (label, url)} from the Phase 2b form; run_id '' means every run."""
    try:
        with open(CODE_LINKS_FILE, encoding="utf-8", newline="") as f:
            return {(r["participant"], r["run_id"]): (r["label"], r["url"]) for r in csv.DictReader(f)}
    except OSError:
        return {}


def read_results(name: str) -> list[dict]:
    with open(RESULTS_DIR / name, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def deployed_model_html() -> str:
    return f"""
<div class="cs-card" style="--tone:#d97706">
  <div class="cs-kicker">The model in this app</div>
  <div class="cs-tone" style="font-size:26px">Fine-tuned Twitter-RoBERTa</div>
  <div class="cs-meaning"><code>{html.escape(MODEL_ID)}</code> on the Hugging Face Hub, fine-tuned from
  <code>cardiffnlp/twitter-roberta-base-sentiment-latest</code> (a RoBERTa-base model already trained on tweets for sentiment).</div>
  <ul class="cs-list">
    <li><b>Input:</b> the customer's last message, paired with the earlier conversation (max 256 tokens, oldest turns cut first).</li>
    <li><b>Training:</b> all 405 labeled train + validation conversations, 4 epochs (chosen on validation), learning rate 3e-5,
        batch size 16, class-weighted loss so rare tones count, seed 42.</li>
    <li><b>Runs:</b> on a CPU, free, with no API key and no per-prediction cost. About 500 MB.</li>
    <li><b>Credit:</b> the recipe is <b>Khurram Shafique</b>'s best competition run (Phase 2b run3). <b>Aseel Salameh</b> first showed
        that this tweet-trained model suits the task, using it without fine-tuning.</li>
  </ul>
</div>"""


# Elijah Zinsli's RoBERTa-large run ties with ours on the leaderboard, but we did not re-train it, so it has
# no validation score. Its speed and size were measured on one laptop CPU (8 threads, 256 tokens, median of
# 30 validation items): RoBERTa-large took 0.199 s per prediction and our model 0.062 s, so 3.2 times as long.
LARGE_SLOWDOWN = 0.199 / 0.062
LARGE_SIZE_MB = 1421  # 355 million parameters in float32


def large_model_row(our_seconds: float) -> str:
    """A row for Elijah Zinsli's fine-tuned RoBERTa-large, with its score from the leaderboard."""
    try:
        run = next(r for r in read_results("leaderboard_full_test.csv")
                   if r["participant"] == "Elijah Zinsli" and r["run_id"] == "run3")
    except (OSError, StopIteration):
        return ""
    return (f"<tr><td><b>RoBERTa-large, fine-tuned</b><br><span class='cs-dim'>Elijah Zinsli's run3 · "
            f"not re-trained by us, test F1 is his submitted run</span></td>"
            f"<td>–</td><td>{float(run['macro_f1_full_test']):.3f}</td>"
            f"<td>about {our_seconds * LARGE_SLOWDOWN:.2f} s<br><span class='cs-dim'>{LARGE_SLOWDOWN:.1f}× ours*</span></td>"
            f"<td>{LARGE_SIZE_MB:,} MB</td><td>No</td></tr>")


def candidates_html() -> str:
    """Phase 3 Step 1: score plus practical criteria for each candidate."""
    try:
        rows = read_results("candidates_validation.csv")
    except OSError:
        return message_html("The candidate comparison file (outputs/phase3/candidates_validation.csv) was not found.", "warn")
    names = {
        "tfidf_lr": ("TF-IDF + logistic regression", "Our Phase 2a baseline"),
        "twitter_roberta_frozen_lr": ("Twitter-RoBERTa, frozen + logistic regression", "Idea: Aseel Salameh"),
        "twitter_roberta_finetuned": ("Twitter-RoBERTa, fine-tuned", "Idea: Khurram Shafique · <b>used in this app</b>"),
        "claude_zero_shot": ("Claude, zero-shot LLM", "Our LLM baseline · <b>not used: paid API</b>"),
    }
    body = ""
    for r in rows:
        name, note = names.get(r["candidate"], (r["candidate"], ""))
        paid = r["needs_paid_api"] == "True"
        size = "none (remote API)" if paid else f"{float(r['model_size_mb']):.0f} MB"
        cls = ' class="cs-hl"' if r["candidate"] == "twitter_roberta_finetuned" else (' class="cs-off"' if paid else "")
        body += (f"<tr{cls}><td><b>{name}</b><br><span class='cs-dim'>{note}</span></td>"
                 f"<td>{float(r['validation_macro_f1']):.3f}</td><td>{float(r['test_macro_f1']):.3f}</td>"
                 f"<td>{float(r['seconds_per_prediction_cpu']):.3f} s</td><td>{size}</td>"
                 f"<td>{'Yes, every prediction' if paid else 'No'}</td></tr>")
        if r["candidate"] == "twitter_roberta_finetuned":
            body += large_model_row(float(r["seconds_per_prediction_cpu"]))
    return f"""
<div class="cs-card">
  <b>Why we chose it: the top candidates side by side</b>
  <table class="cs-table">
    <tr><th>Candidate</th><th>Validation F1</th><th>Test F1</th><th>Time per prediction (CPU)</th><th>Model size</th><th>Paid API?</th></tr>
    {body}
  </table>
  <p class="cs-dim" style="margin-top:10px">Macro F1 averages the five tones equally. Test F1 is on all 101 held-out conversations.
  Claude scored highest, but it would need a paid API call for every prediction, so the deployed app does not use it.
  The fine-tuned Twitter-RoBERTa is the best free model that runs on a CPU. Elijah Zinsli's RoBERTa-large scores
  the same on test (0.462 against 0.461) but is about three times as big and three times as slow.
  Validation F1: trained on the 302 training conversations. Test F1: retrained on all 405 (train + validation), so these
  rows can differ slightly from the matching runs in the leaderboard below, which were trained the way each person submitted them.
  Times were measured one prediction at a time on a CPU (src/phase3/compare_candidates.py).
  * RoBERTa-large was not in that run: its time is our model's time multiplied by 3.2, the ratio we measured
  for the two models on one laptop CPU (0.199 s against 0.062 s).</p>
</div>"""


def leaderboard_html() -> str:
    """Every competition run plus our own models, scored on the full test set."""
    try:
        rows = read_results("leaderboard_full_test.csv")
    except OSError:
        return message_html("The leaderboard file (outputs/phase3/leaderboard_full_test.csv) was not found.", "warn")
    # Best test F1 first; rows with the same score (to 3 decimals) share a rank
    rows.sort(key=lambda r: (-round(float(r["macro_f1_full_test"]), 3), r["participant"], r["run_id"]))
    links = code_links()
    body, rank, prev = "", 0, None
    for i, r in enumerate(rows, 1):
        ours = r["type"] != "participant"
        score = round(float(r["macro_f1_full_test"]), 3)
        if score != prev:
            rank, prev = i, score
        tag = ""
        cls = ""
        if r["run_id"] == "final-model":
            tag, cls = '<span class="cs-pill correct">in this app</span>', ' class="cs-hl"'
        elif r["run_id"].startswith("llm-"):
            tag, cls = '<span class="cs-pill mistake">paid API, not deployed</span>', ' class="cs-off"'
        elif ours:
            tag = '<span class="cs-pill info">our baseline</span>'
        partial = int(r["test_items_scored"]) < 101
        f1 = f"{float(r['macro_f1_full_test']):.3f}" + ("*" if partial else "")
        pub = f"{float(r['macro_f1_public']):.3f}" if r["macro_f1_public"] else "–"
        priv = f"{float(r['macro_f1_private']):.3f}" if r["macro_f1_private"] else "–"
        who = "Team 9 (us)" if ours else html.escape(r["participant"])
        if ours:
            label, url = "Our repo", REPO_URL
        else:
            label, url = links.get((r["participant"], r["run_id"])) or links.get((r["participant"], ""), ("", ""))
        code = (f'<a href="{html.escape(url)}" target="_blank" rel="noopener">{label} ↗</a>' if url else "–")
        body += (f"<tr{cls}><td>{rank}</td><td>{who}</td><td>{html.escape(r['run_id'])}</td>"
                 f"<td>{html.escape(r['description'])} {tag}</td><td><b>{f1}</b></td>"
                 f"<td>{float(r['accuracy_full_test']):.0%}</td><td>{pub}</td><td>{priv}</td><td>{code}</td></tr>")
    n_part = sum(r["type"] == "participant" for r in rows)
    people = len({r["participant"] for r in rows if r["type"] == "participant"})
    return f"""
<div class="cs-card">
  <b>Full competition leaderboard</b>: {n_part} runs from {people} participants plus our own models, all re-scored on the
  <b>full</b> 101-conversation test set (Kaggle only showed the 50 public ones during the competition).
  Sorted by Macro F1 on the full test set, best first.
  <table class="cs-table">
    <tr><th>#</th><th>Who</th><th>Run</th><th>Approach</th><th>Test macro F1 ▼</th><th>Accuracy</th>
        <th>Public (50)</th><th>Private (51)</th><th>Code</th></tr>
    {body}
  </table>
  <p class="cs-dim" style="margin-top:10px">* scored on 50 of the 101 test conversations only.
  Differences of about 0.01 are one or two conversations, so the top three fine-tuned runs are effectively tied.
  Code links are the ones each participant gave in the Phase 2b form.</p>
</div>"""


# ---------------------------------------------------------------- why this label

MAX_UNITS = 60  # longer messages are explained in groups of words, to keep it fast on a CPU
PREDICTED = "The model's answer"


def split_units(text: str) -> list[str]:
    words = text.split()
    if len(words) <= MAX_UNITS:
        return words
    size = math.ceil(len(words) / MAX_UNITS)
    return [" ".join(words[i:i + size]) for i in range(0, len(words), size)]


def split_sentences(text: str) -> list[str]:
    parts = [p.strip() for p in re.split(r"(?<=[.!?])\s+", text) if p.strip()]
    return parts if len(parts) > 1 else []


def split_turns(context: str) -> list[str]:
    return [t.strip() for t in (context or "").split("|") if t.strip()]


CTX_MAX_UNITS = 40  # word units tested across all earlier turns together


def context_units(turns: list[str]) -> tuple[list[tuple[str, list[str]]], bool]:
    """Split each earlier turn into (role prefix, word units); group words when the context is long."""
    parsed = []
    for t in turns:
        role, sep, text = t.partition(" - ")
        if not sep:
            role, text = "", t
        parsed.append((role.strip(), text.split()))
    total = sum(len(w) for _, w in parsed)
    size = max(1, math.ceil(total / CTX_MAX_UNITS))
    grouped = [(r, [" ".join(w[i:i + size]) for i in range(0, len(w), size)]) for r, w in parsed]
    return grouped, size > 1


def join_context(parsed: list[tuple[str, list[str]]]) -> str:
    return " | ".join((f"{r} - " if r else "") + " ".join(w) for r, w in parsed if w or r)


def explain(last: str, context: str):
    """Leave-one-out explanation: remove each word (and each earlier turn) and measure the change.

    One batched model call scores the full input plus every variant, so any tone can be
    explained afterwards without running the model again.
    """
    last, context = strip_prefix(last or ""), (context or "").strip()
    if not last:
        return None, message_html("Please enter the customer's last message.", "warn")
    if len(last) + len(context) > MAX_CHARS:
        return None, message_html(f"Please keep the message and context under {MAX_CHARS:,} characters.", "warn")
    if not any(ch.isalpha() or unicodedata.category(ch) == "So" for ch in last):
        return None, message_html("The message has no words or emoji to explain.", "warn")
    units, sents, turns = split_units(last), split_sentences(last), split_turns(context)
    msgs = ([last] + [" ".join(units[:i] + units[i + 1:]) for i in range(len(units))]
            + [" ".join(sents[:i] + sents[i + 1:]) for i in range(len(sents))] + [last] * len(turns))
    ctxs = ([context] * (1 + len(units) + len(sents))
            + [" | ".join(turns[:j] + turns[j + 1:]) for j in range(len(turns))])
    if turns:  # the last message with no earlier conversation at all
        msgs.append(last)
        ctxs.append("")
    parsed, ctx_grouped = context_units(turns)
    ctx_index = [(j, i) for j, (_, w) in enumerate(parsed) for i in range(len(w))]
    for j, i in ctx_index:  # the context with one earlier word (or word group) deleted
        variant = [(r, w[:i] + w[i + 1:] if jj == j else w) for jj, (r, w) in enumerate(parsed)]
        msgs.append(last)
        ctxs.append(join_context(variant))
    try:
        t0 = time.perf_counter()
        probs = get_classifier().predict_proba(msgs, ctxs)
        dt = time.perf_counter() - t0
    except Exception as exc:
        return None, message_html(f"The model could not process this input ({type(exc).__name__}).", "warn")
    u, n, t = len(units), len(sents), len(turns)
    no_ctx = probs[1 + u + n + t] if turns else None
    c0 = 1 + u + n + t + (1 if turns else 0)
    state = {"units": units, "sents": sents, "turns": turns, "grouped": len(last.split()) > MAX_UNITS,
             "base": probs[0], "words": probs[1:1 + u], "sent_probs": probs[1 + u:1 + u + n],
             "turn_probs": probs[1 + u + n:1 + u + n + t], "ctx_parsed": parsed, "ctx_index": ctx_index,
             "ctx_probs": probs[c0:], "ctx_grouped": ctx_grouped, "no_ctx": no_ctx, "seconds": dt}
    return state, render_explanation(state, PREDICTED)


def _pts(x: float) -> str:
    """A probability change in percentage points, e.g. 0.12 -> '12 points'."""
    n = round(abs(x) * 100)
    return f"{n} point" + ("" if n == 1 else "s")


def render_explanation(state, tone_choice: str) -> str:
    if not state:
        return '<div class="cs-empty">Enter a message and press <b>Explain</b>.</div>'
    base = state["base"]
    predicted = int(base.argmax())
    k = predicted if tone_choice == PREDICTED else next(i for i, t in enumerate(LABELS) if TONES[t][0] == tone_choice)
    short, colour, emoji, _ = TONES[LABELS[k]]
    tone_name = f'<b style="color:{colour}">{emoji} {short}</b>'
    full = float(base[k])
    units = state["units"]
    without = [float(p[k]) for p in state["words"]]          # the tone's score with that word deleted
    effects = [full - w for w in without]                    # > 0: deleting it lowers the tone, so it is evidence for it

    # Deleting any word nudges the score a little, even "a" or "in", because the sentence becomes slightly
    # broken. Changes below NOISE are treated as no real effect rather than read as meaning.
    NOISE, STRONG = 0.05, 0.20
    tops_without = [int(p.argmax()) for p in state["words"]]
    close_call = float(base[predicted]) < 0.5  # Low confidence: small changes can tip the answer

    def tier(e: float, new_top: int) -> tuple[str, str]:
        """(label, css class) for an effect on tone k; new_top is the model's answer without that part."""
        if k == predicted and new_top != predicted and e > 0:
            t = TONES[LABELS[new_top]]
            if close_call:
                return f"tips a close call: without it, the model says {t[2]} {t[0]} ({_pts(e)})", "pro"
            return f"decides the answer: without it, the model says {t[2]} {t[0]}", "pro"
        if abs(e) < NOISE:
            return "too small to matter (under 5 points)", "dim"
        size = "strong" if abs(e) >= STRONG else "small"
        return f"{size} evidence {'for' if e > 0 else 'against'} {short} ({_pts(e)})", "pro" if e > 0 else "con"

    # 1. the answer, and the one-sentence summary of what drives it
    if k == predicted:
        answer = f"The model says {tone_name}, with a score of <b>{full:.0%}</b>."
    else:
        p = TONES[LABELS[predicted]]
        answer = (f"The model's answer is <b>{p[2]} {p[0]}</b> ({float(base[predicted]):.0%}). "
                  f"Here we look at {tone_name}, which it scored only <b>{full:.0%}</b>: which words held it back?")
    order = sorted(range(len(units)), key=lambda j: abs(effects[j]), reverse=True)
    q = lambda j: f"<b>“{html.escape(units[j])}”</b>"  # noqa: E731
    decisive = [j for j in order if k == predicted and tops_without[j] != predicted and effects[j] > 0]
    meaningful = [j for j in order if abs(effects[j]) >= NOISE]
    rest = [j for j in order if j not in decisive]
    rest_max = max([abs(effects[j]) for j in rest] + [0.0])
    if close_call and k == predicted:
        ranked_tones = sorted(range(len(LABELS)), key=lambda x: float(base[x]), reverse=True)
        others = ", ".join(f"{TONES[LABELS[x]][0]} ({float(base[x]):.0%})" for x in ranked_tones[1:3])
        summary = (f"<b>This is a close call.</b> {short} ({full:.0%}) is only just ahead of {others}, so deleting "
                   f"{'almost any word' if len(decisive) > len(units) / 2 else 'some words'} tips the answer to another "
                   f"tone. Treat these words as hints, not reasons. The biggest change comes from {q(order[0])} "
                   f"({_pts(abs(effects[order[0]]))}).")
    elif decisive:
        j = decisive[0]
        t = TONES[LABELS[tops_without[j]]]
        summary = (f"{'One word decides' if len(decisive) == 1 else 'A few words decide'} this answer: "
                   f"{', '.join(q(x) for x in decisive)}. Without {q(j)}, the {short} score falls from {full:.0%} to "
                   f"{without[j]:.0%} and the model says <b>{t[2]} {t[0]}</b> instead. "
                   + (f"Every other word changes the score by {_pts(rest_max)} or less." if rest else ""))
    elif meaningful and abs(effects[meaningful[0]]) >= STRONG:
        j = meaningful[0]
        summary = (f"{q(j)} is the strongest evidence {'for' if effects[j] > 0 else 'against'} {short}: without it the "
                   f"score {'falls' if effects[j] > 0 else 'rises'} from {full:.0%} to {without[j]:.0%}, "
                   "but no single word changes the answer.")
    elif meaningful:
        summary = (f"No single word decides it. The biggest change from deleting one word is {_pts(abs(effects[order[0]]))} "
                   f"({q(order[0])}), and the answer stays the same without any one word.")
    else:
        summary = (f"No single word matters: deleting any one word changes the {short} score by less than 5 points. "
                   "The model is reading the message as a whole; see the sentences and earlier turns below.")

    # 2. a worked example with the word that changed the score most
    i = order[0]
    shown = " ".join(units[:i] + units[i + 1:]) or "(empty)"
    change = "fell" if effects[i] > 0 else "rose"
    steps = f"""
<ol class="cs-steps">
  <li>We give the model the full message. Score for {short}: <b>{full:.0%}</b>.</li>
  <li>We delete one word, {q(i)}, and ask again:
      <div class="cs-quote">{html.escape(shown)}</div>Score for {short}: <b>{without[i]:.0%}</b>.</li>
  <li>The score {change} by <b>{_pts(effects[i])}</b> without that word.</li>
</ol>
<p class="cs-dim" style="margin:6px 0 0">We repeat this for every word, every sentence and every earlier turn.
It does not look inside the model: it only watches how the answer changes. Deleting <i>any</i> word, even “a” or
“in”, moves the score a few points because the sentence becomes slightly broken, so changes under 5 points are
treated as no real effect.</p>"""

    # 3. every word coloured by its tier
    spans = ""
    for j, (w, e) in enumerate(zip(units, effects)):
        if abs(e) < NOISE:
            bg = "rgba(148,163,184,.15)"
        else:
            strong = abs(e) >= STRONG or j in decisive
            a = 0.8 if strong else 0.35
            bg = f"rgba(22,163,74,{a})" if e > 0 else f"rgba(220,38,38,{a})"
        spans += (f'<span class="cs-w" style="background:{bg}" title="Without this word: {full - e:.0%} '
                  f'instead of {full:.0%}">{html.escape(w)}</span> ')

    def row(label: str, e: float, o: float, new_top: int) -> str:
        text, cls = tier(e, new_top)
        cell = f"<span class='cs-dim'>{text}</span>" if cls == "dim" else f"<span class='cs-chip {cls}'>{text}</span>"
        return (f"<tr><td>{label}</td><td>{o:.0%} <span class='cs-dim'>(instead of {full:.0%})</span></td>"
                f"<td>{cell}</td></tr>")

    if meaningful:
        word_table = (f'<table class="cs-table"><tr><th>Word</th><th>{short} score without it</th><th>What it means</th></tr>'
                      + "".join(row(f"<b>{html.escape(units[j])}</b>", effects[j], without[j], tops_without[j])
                                for j in meaningful[:8])
                      + "</table>")
        hidden = len(units) - len(meaningful[:8])
        if hidden:
            word_table += (f'<p class="cs-dim" style="margin:6px 0 0">The other {hidden} word'
                           f'{"s" if hidden != 1 else ""} changed the score by less than 5 points each.</p>')
    else:
        word_table = f'<p>No word changes the {short} score by 5 points or more.</p>'

    def part_card(title: str, labels: list[str], part_probs) -> str:
        outs = [float(p[k]) for p in part_probs]
        rows = "".join(row(lab, full - o, o, int(p.argmax())) for lab, o, p in zip(labels, outs, part_probs))
        return (f'<div class="cs-card" style="margin-top:12px"><b>{title}</b>'
                f'<table class="cs-table"><tr><th>Removed</th><th>{short} score without it</th><th>What it means</th></tr>'
                f"{rows}</table></div>")

    sents_html = ""
    if state["sents"]:
        sents_html = part_card("Each sentence of the message, removed one at a time",
                               [html.escape(t[:160]) for t in state["sents"]], state["sent_probs"])
    def word_span(w: str, e: float, strong: bool) -> str:
        if abs(e) < NOISE:
            bg = "rgba(148,163,184,.15)"
        else:
            a = 0.8 if strong or abs(e) >= STRONG else 0.35
            bg = f"rgba(22,163,74,{a})" if e > 0 else f"rgba(220,38,38,{a})"
        return (f'<span class="cs-w" style="background:{bg}" title="Without this: {full - e:.0%} '
                f'instead of {full:.0%}">{html.escape(w)}</span> ')

    # the whole conversation, every word coloured; each earlier turn also gets its whole-turn effect
    ctx_effects = {key: full - float(p[k]) for key, p in zip(state["ctx_index"], state["ctx_probs"])}
    ctx_tops = {key: int(p.argmax()) for key, p in zip(state["ctx_index"], state["ctx_probs"])}
    bubbles = ""
    for j, ((role, words), tp) in enumerate(zip(state["ctx_parsed"], state["turn_probs"])):
        agent = "agent" in role.lower()
        e_turn = full - float(tp[k])
        badge_text, badge_cls = tier(e_turn, int(tp.argmax()))
        badge = (f"<span class='cs-dim'>whole turn: {badge_text}</span>" if badge_cls == "dim"
                 else f"<span class='cs-chip {badge_cls}'>whole turn: {badge_text}</span>")
        spans_j = "".join(
            word_span(w, ctx_effects[(j, i)], k == predicted and ctx_tops[(j, i)] != predicted and ctx_effects[(j, i)] > 0)
            for i, w in enumerate(words))
        bubbles += (f'<div class="cs-turn {"cs-agent" if agent else "cs-customer"}">'
                    f'<span class="cs-who">{"@AmazonHelp" if agent else "Customer"}</span>'
                    f'<div class="cs-bubble cs-xbubble">{spans_j}</div><div class="cs-badge">{badge}</div></div>')
    last_spans = "".join(word_span(w, e, j in decisive) for j, (w, e) in enumerate(zip(units, effects)))
    bubbles += ('<div class="cs-turn cs-customer cs-target"><span class="cs-who">Customer · message being classified</span>'
                f'<div class="cs-bubble cs-xbubble">{last_spans}</div></div>')

    ctx_list = sorted(ctx_effects.items(), key=lambda kv: abs(kv[1]), reverse=True)
    ctx_meaningful = [(key, e) for key, e in ctx_list if abs(e) >= NOISE]
    if not state["turns"]:
        ctx_line = "No earlier conversation was given, so only the last message is tested."
    elif ctx_meaningful:
        (j, i), e = ctx_meaningful[0]
        w = state["ctx_parsed"][j][1][i]
        ctx_line = (f"In the earlier conversation, the biggest single change comes from <b>“{html.escape(w)}”</b>: "
                    f"{'evidence for' if e > 0 else 'evidence against'} {short}, {_pts(e)}.")
    else:
        ctx_line = (f"No single word in the earlier conversation changes the {short} score by 5 points or more; "
                    "the context matters only as a whole, if at all (see each turn's badge).")
    if state["no_ctx"] is not None:
        nc = state["no_ctx"]
        nc_top = int(nc.argmax())
        e_all = full - float(nc[k])
        t_nc = TONES[LABELS[nc_top]]
        if k == predicted and nc_top != predicted:
            whole = (f"<b>The conversation as a whole changes the answer:</b> without any earlier turns, the model says "
                     f"<b>{t_nc[2]} {t_nc[0]}</b> ({float(nc[nc_top]):.0%}) and {short} is {float(nc[k]):.0%}.")
        elif abs(e_all) < NOISE:
            whole = f"Without any earlier turns, {short} is {float(nc[k]):.0%}: the context barely matters here."
        else:
            whole = (f"Without any earlier turns, {short} is {float(nc[k]):.0%} instead of {full:.0%} "
                     f"({'the context supports it' if e_all > 0 else 'the context holds it back'}, {_pts(e_all)}), "
                     "and the answer stays the same.")
        ctx_line = whole + "<br>" + ctx_line
    grouped_note = (" Long earlier turns are tested in small groups of words, to keep it fast."
                    if state["ctx_grouped"] else "")
    turns_html = f"""
<div class="cs-card" style="margin-top:12px">
  <b>The whole conversation, coloured the same way</b>
  <p class="cs-dim" style="margin:4px 0 8px">Each word of the earlier turns is also deleted one at a time (with the last
  message kept as it is), and each whole turn is removed once.{grouped_note}</p>
  <p style="margin:0 0 8px">{ctx_line}</p>
  <div class="cs-chat">{bubbles}</div>
</div>"""

    # how many times the model ran, and on what
    n_w, n_s, n_t, n_c = len(units), len(state["sents"]), len(state["turns"]), len(state["ctx_index"])
    runs = 1 + n_w + n_s + n_t + n_c + (1 if n_t else 0)
    grouped = " (groups of words, to keep it fast)" if state.get("grouped") else ""
    parts = [("Full message, as written", 1),
             (f"Message with one word deleted{grouped}", n_w),
             ("Message with one sentence deleted", n_s),
             ("Message with no earlier conversation at all", 1 if n_t else 0),
             ("Conversation with one earlier turn deleted", n_t),
             ("Conversation with one earlier word deleted" + (" (groups of words)" if state["ctx_grouped"] else ""), n_c)]
    run_rows = "".join(f"<tr><td>{label}</td><td><b>{n}</b></td></tr>" for label, n in parts if n)
    if not n_s:
        run_rows += "<tr><td class='cs-dim'>Sentences: skipped, the message is one sentence</td><td class='cs-dim'>0</td></tr>"
    if not n_t:
        run_rows += "<tr><td class='cs-dim'>Earlier turns: skipped, no earlier conversation given</td><td class='cs-dim'>0</td></tr>"
    secs = state["seconds"]
    stats_html = f"""
<div class="cs-card" style="margin-top:12px">
  <b>How many times the model ran: {runs}</b>
  <table class="cs-table"><tr><th>Version of the input</th><th>Runs</th></tr>{run_rows}
    <tr><td><b>Total</b></td><td><b>{runs}</b></td></tr></table>
  <p class="cs-dim" style="margin:8px 0 0">All {runs} versions went to the model together in one batch:
  {secs:.2f} s in total, about {secs / runs * 1000:.0f} ms per version. Switching “Explain which tone?” re-uses these
  results, so the model does not run again.</p>
</div>"""

    return f"""
<div class="cs-card" style="--tone:{colour}">
  <div class="cs-kicker">The answer</div>
  <p style="margin:4px 0 0">{answer}</p>
  <p style="margin:8px 0 0">{summary}</p>
</div>
<div class="cs-card" style="margin-top:12px">
  <b>How we find the words that matter</b>
  {steps}
</div>
<div class="cs-card" style="margin-top:12px">
  <b>Every word of the message, coloured by its effect on {short}</b>
  <div class="cs-words" style="margin-top:8px">{spans}</div>
  <div class="cs-legend-row">
    <span class="cs-leg"><span class="cs-key" style="background:rgba(22,163,74,.8)"></span> strong evidence for {short} (20+ points, or decides the answer)</span>
    <span class="cs-leg"><span class="cs-key" style="background:rgba(22,163,74,.35)"></span> small evidence for (5–20 points)</span>
    <span class="cs-leg"><span class="cs-key" style="background:rgba(220,38,38,.6)"></span> evidence against</span>
    <span class="cs-leg"><span class="cs-key" style="background:rgba(148,163,184,.4)"></span> too small to matter (under 5 points)</span>
  </div>
  <div class="cs-dim" style="font-size:14px;margin-top:4px">Hover a word to see the score without it.</div>
  <div style="margin-top:12px"><b>Words that change the score by 5 points or more</b>{word_table}</div>
</div>
{sents_html}
{turns_html}
{stats_html}
<p class="cs-dim" style="margin-top:10px"><b>Limits.</b> Each word is tested on its own. When two words say the same thing
(for example “thanks” and “appreciate”), deleting one leaves the other, so both can look weaker than they are.</p>"""


# ---------------------------------------------------------------- how it works


def pipeline_html() -> str:
    steps = [
        ("1", "You paste the conversation",
         "The customer's last message (required) and, optionally, the earlier turns.",
         "Empty, word-less or over-long input gets a clear message instead of a prediction."),
        ("2", "It is turned into tokens",
         "The last message and the earlier turns become one input of word pieces.",
         "RoBERTa tokenizer, pair input, max 256 tokens; the oldest turns are cut first."),
        ("3", "The model reads it",
         "A language model trained on tweets, then fine-tuned on our 405 labeled conversations.",
         f"{html.escape(MODEL_ID)} (Twitter-RoBERTa-base, about 125M parameters), on a CPU."),
        ("4", "You get the tone",
         "A probability for each of the five tones. The highest is the answer, with its confidence.",
         "Softmax over 5 classes. Shown with a High / Medium / Low band and the runner-up."),
    ]
    boxes = "".join(
        f'<div class="cs-step"><div class="cs-num">{n}</div><b>{t}</b><p>{plain}</p><p class="cs-dim">{tech}</p></div>'
        + ('<div class="cs-arrow">→</div>' if n != "4" else "")
        for n, t, plain, tech in steps
    )
    return f'<h3>From conversation to tone</h3><div class="cs-flow">{boxes}</div>'


def tones_html() -> str:
    rows = "".join(
        f"<tr><td style='white-space:nowrap'><span style='color:{colour}'>{emoji} <b>{short}</b></span></td><td>{meaning}</td></tr>"
        for short, colour, emoji, meaning in TONES.values()
    )
    return (f'<h3>The five tones</h3><div class="cs-card"><table class="cs-table" style="margin-top:0">{rows}</table>'
            '<p class="cs-dim" style="margin-top:10px">Summarised from our annotation guidelines. The model labels only the '
            "customer's <b>last</b> message: earlier turns are context, and the agent's tone is not judged.</p></div>")


def predict_json(last_message: str, context: str = "") -> dict:
    """API: tone of the customer's last message as plain JSON (no HTML)."""
    last_message = strip_prefix(last_message or "")
    context = (context or "").strip()
    if not last_message:
        raise gr.Error("The customer's last message is empty.")
    if len(last_message) + len(context) > MAX_CHARS:
        raise gr.Error(f"Message and context must be under {MAX_CHARS:,} characters in total.")
    if not any(ch.isalpha() or unicodedata.category(ch) == "So" for ch in last_message):
        raise gr.Error("The message has no words or emoji, so there is no tone to judge.")
    pred = get_classifier().predict(last_message, context)
    return {
        "tone": pred.label,
        "confidence": round(pred.confidence, 4),
        "confidence_band": band(pred.confidence)[0],
        "probabilities": {k: round(v, 4) for k, v in pred.probabilities.items()},
        "seconds": round(pred.seconds, 3),
    }


# ---------------------------------------------------------------- layout

CSS = """
.gradio-container {max-width: 1180px !important; margin: auto}
#cs-hero {padding: 22px 26px; border-radius: 16px; color: #fff;
  background: linear-gradient(120deg,#0f172a 0%,#78350f 60%,#b45309 100%)}
#cs-hero {position: relative}
.cs-repo {position:absolute; top:18px; right:22px; display:inline-flex; align-items:center; gap:6px;
  padding:6px 14px; border-radius:999px; background:rgba(255,255,255,.14); color:#fff !important;
  font-size:15px; font-weight:600; text-decoration:none !important}
.cs-repo:hover {background:rgba(255,255,255,.26)}
#cs-hero h1 {margin:0; font-size: 30px; color:#fff}
#cs-hero p {margin:6px 0 12px; opacity:.85; font-size:16px}
.cs-legend {display:flex; flex-wrap:wrap; gap:12px; margin-top:4px}
.cs-legend span {background:rgba(255,255,255,.14); border-radius:999px; padding:8px 18px; font-size:18px; font-weight:600}
.cs-chat {display:flex; flex-direction:column; gap:8px; padding:12px; border-radius:12px;
  background: var(--block-background-fill); border:1px solid var(--border-color-primary)}
.cs-turn {display:flex; flex-direction:column; max-width:82%}
.cs-agent {align-self:flex-end; align-items:flex-end}
.cs-who {font-size:12px; opacity:.6; margin:0 6px 2px}
.cs-bubble {padding:8px 12px; border-radius:14px; font-size:15px; line-height:1.35}
.cs-customer .cs-bubble {background:#e2e8f0; color:#0f172a; border-bottom-left-radius:4px}
.cs-agent .cs-bubble {background:#0a84ff; color:#fff; border-bottom-right-radius:4px}
.cs-target .cs-bubble {background:#fff; color:#0f172a; outline:3px solid #d97706}
.cs-empty {opacity:.6; padding:24px; text-align:center; border:1px dashed var(--border-color-primary); border-radius:12px}
.cs-card {border-radius:14px; padding:18px 20px; border:1px solid var(--border-color-primary);
  border-left:8px solid var(--tone,#94a3b8); background: var(--block-background-fill)}
.cs-kicker {font-size:13px; text-transform:uppercase; letter-spacing:.06em; opacity:.6}
.cs-tone {font-size:34px; font-weight:800; color:var(--tone); margin:2px 0}
.cs-meaning {opacity:.85; margin-bottom:10px}
.cs-meter {height:10px; border-radius:99px; background:rgba(148,163,184,.3); overflow:hidden}
.cs-meter div {height:100%; background:var(--tone)}
.cs-conf {margin-top:8px; font-size:15px}
.cs-time {margin-top:10px; font-size:13px; opacity:.6}
.cs-verdict {margin-top:12px; padding:8px 12px; border-radius:10px; font-weight:600}
.cs-verdict b {color:inherit}
#cs-why-btn, .cs-why-btn {background:#0a84ff !important; color:#fff !important; border:none; font-weight:600}
#cs-why-btn:hover, .cs-why-btn:hover {background:#0071e3 !important; color:#fff !important}
.cs-verdict.ok {background:#dcfce7; color:#166534}
.cs-verdict.bad {background:#fee2e2; color:#991b1b}
.cs-msg.cs-warn {border-left-color:#f59e0b}
.cs-notes {padding:14px 16px; border-radius:12px; background:rgba(217,119,6,.08); border:1px solid rgba(217,119,6,.25)}
.cs-notes p {margin:8px 0 0}
.cs-pill {font-size:13px; font-weight:700; padding:3px 10px; border-radius:999px}
.cs-pill.correct {background:#dcfce7; color:#166534}
.cs-pill.mistake {background:#fee2e2; color:#991b1b}
.cs-table {width:100%; margin-top:12px; border-collapse:collapse; font-size:15px}
.cs-table th, .cs-table td {text-align:left; padding:6px 8px; border-bottom:1px solid var(--border-color-primary)}
.cs-bar {height:6px; border-radius:99px; background:rgba(148,163,184,.25); margin-bottom:3px; max-width:160px}
.cs-bar div {height:100%; border-radius:99px}
.cs-dim {opacity:.6}
.cs-hl td {background:rgba(217,119,6,.14)}
.cs-off td {opacity:.7}
.cs-list {margin:6px 0 0 18px; padding:0}
.cs-list li {margin:4px 0}
.cs-pill.info {background:#fef3c7; color:#92400e}
.cs-pill {white-space:nowrap}
.cs-table a {white-space:nowrap}
.cs-flow {display:flex; align-items:stretch; gap:6px; flex-wrap:wrap; margin-bottom:8px}
.cs-step {flex:1 1 180px; padding:14px; border-radius:12px; border:1px solid var(--border-color-primary);
  background: var(--block-background-fill)}
.cs-step p {margin:6px 0 0; font-size:15px}
.cs-num {width:26px; height:26px; border-radius:99px; background:#d97706; color:#fff; display:flex;
  align-items:center; justify-content:center; font-weight:700; margin-bottom:6px}
.cs-arrow {align-self:center; font-size:22px; opacity:.5}
.cs-words {font-size:20px; line-height:2.1}
.cs-w {padding:2px 4px; border-radius:6px}
.cs-legend-row {margin-top:8px; font-size:14px; display:flex; align-items:center; flex-wrap:wrap; gap:6px}
.cs-key {display:inline-block; width:14px; height:14px; border-radius:4px; flex:none}
.cs-leg {display:inline-flex; align-items:center; gap:6px; margin-right:14px}
.cs-chips {display:flex; flex-wrap:wrap; gap:6px; margin-top:6px}
.cs-chip {padding:4px 10px; border-radius:999px; font-size:15px}
.cs-chip.pro {background:rgba(22,163,74,.18)}
.cs-chip.con {background:rgba(220,38,38,.18)}
.cs-steps {margin:8px 0 0 20px; padding:0}
.cs-xbubble {background:transparent !important; border:1px solid var(--border-color-primary); color:inherit !important;
  line-height:1.9}
.cs-badge {font-size:13px; margin-top:3px}
.cs-steps li {margin:6px 0}
.cs-quote {margin:6px 0; padding:6px 10px; border-left:3px solid #d97706; background:rgba(217,119,6,.08);
  border-radius:6px; font-style:italic}
.cs-after {opacity:.5}
.cs-after-note {margin:6px 0 0; padding-top:8px; border-top:1px dashed var(--border-color-primary);
  font-size:13px; opacity:.7; text-align:center}
/* Example sections: a faint tint and a thin left edge tell them apart without shouting. */
.cs-ex-demo {background: rgba(217,119,6,.07) !important; border-left: 3px solid rgba(245,158,11,.55) !important}
.cs-ex-tones {background: rgba(20,184,166,.06) !important; border-left: 3px solid rgba(45,212,191,.45) !important}
"""

# Runs in the browser after an example row is clicked: wait for the section to close, then bring the
# conversation preview into view.
SCROLL_TO_PREVIEW_JS = """() => {
  setTimeout(() => document.getElementById('cs-preview')?.scrollIntoView({behavior: 'smooth', block: 'center'}), 250);
}"""

# The same for the Why this label? tab: bring the filled-in message and the Explain button into view.
SCROLL_TO_EXPLAIN_JS = """() => {
  setTimeout(() => document.getElementById('cs-why-form')?.scrollIntoView({behavior: 'smooth', block: 'start'}), 250);
}"""

HERO = f"""
<div id="cs-hero">
  <a class="cs-repo" href="{REPO_URL}" target="_blank" rel="noopener" title="Code, data and documentation on GitHub">
    <svg viewBox="0 0 16 16" width="18" height="18" aria-hidden="true" fill="currentColor"><path d="M8 0C3.58 0 0 3.58 0 8c0 3.54 2.29 6.53 5.47 7.59.4.07.55-.17.55-.38 0-.19-.01-.82-.01-1.49-2.01.37-2.53-.49-2.69-.94-.09-.23-.48-.94-.82-1.13-.28-.15-.68-.52-.01-.53.63-.01 1.08.58 1.23.82.72 1.21 1.87.87 2.33.66.07-.52.28-.87.51-1.07-1.78-.2-3.64-.89-3.64-3.95 0-.87.31-1.59.82-2.15-.08-.2-.36-1.02.08-2.12 0 0 .67-.21 2.2.82.64-.18 1.32-.27 2-.27.68 0 1.36.09 2 .27 1.53-1.04 2.2-.82 2.2-.82.44 1.1.16 1.92.08 2.12.51.56.82 1.27.82 2.15 0 3.07-1.87 3.75-3.65 3.95.29.25.54.73.54 1.48 0 1.07-.01 1.93-.01 2.2 0 .21.15.46.55.38A8.013 8.013 0 0016 8c0-4.42-3.58-8-8-8z"/></svg>
    GitHub
  </a>
  <h1>Customer tone classification</h1>
  <p>Reads a customer-support conversation from Twitter and tells you the <b>tone of the customer's last message</b>:
  so a support team can spot who needs a human first.</p>
  <div class="cs-legend">{''.join(f'<span>{e} {s}</span>' for s, _, e, _ in TONES.values())}</div>
</div>"""

# Try it examples: real held-out test conversations, one per tone, that the model gets right, plus a
# sarcastic one. Loaded from the bundled test file by id, so the text is exactly as in the dataset.
EXAMPLE_IDS = [
    "2184793",  # Appreciative: "The problem has been solved and thank you so much."
    "1145037",  # Help-seeking: return still not received
    "1058840",  # Neutral: "It's been a daily charge" (Frustrated without the earlier turns)
    "1655095",  # Frustrated: "Already done this 3 times today and tired now."
    "2457208",  # Escalatory: "I feel like sacked from Amazon. And cheated though."
    "2697964",  # Sarcasm: "Still no contact.. Great job!" (Appreciative 87% without the earlier turns)
]


# Demo examples: two the model gets right and three it gets wrong (demo-tour steps 1, 3, 4 and 5, plus a
# sarcastic test message the model takes literally).
DEMO_STEPS = [0, 2, 3, 4]
SARCASM_MISTAKE_ID = "249991"  # "Okay 😮... But hey.. thanks for your ears 🙄": Appreciative 82%, label Help-seeking


def demo_examples() -> list[list[str]]:
    """[[result, last message, earlier conversation], ...]; the result column says right or wrong and why."""
    rows = []
    for i in DEMO_STEPS:
        t = TOUR[i]
        gold = TONES[t["gold"]][0]
        model = TONES[get_classifier().predict(t["last"], t["context"]).label][0]
        if model == gold:
            result = f"✓ Right: model says {gold}, our label is {gold}"
        else:
            result = f"✗ Wrong: model says {model}, our label is {gold}"
        rows.append([result, t["last"], t["context"]])
    try:
        r = next(r for r in load_split("test") if r["id"] == SARCASM_MISTAKE_ID)
    except Exception:  # noqa: BLE001 - no data: show the tour examples only
        return rows
    last = strip_prefix(r["last_customer_message"])
    model = TONES[get_classifier().predict(last, r["context"]).label][0]
    if model != TONES[r["tone"]][0]:
        rows.append([f"✗ Wrong, sarcasm: model says {model}, our label is {TONES[r['tone']][0]}", last, r["context"]])
    return rows


def load_examples() -> list[list[str]]:
    """[[last message, earlier conversation], ...] for EXAMPLE_IDS, from the test split."""
    try:
        by_id = {r["id"]: r for r in load_split("test")}
    except Exception:  # noqa: BLE001 - no data: the page still works, just without examples
        return []
    return [[strip_prefix(by_id[i]["last_customer_message"]), by_id[i]["context"]] for i in EXAMPLE_IDS if i in by_id]


def build() -> gr.Blocks:
    with gr.Blocks(title="Customer tone classification") as demo:
        gr.HTML(HERO)
        gr.api(predict_json, api_name="predict")
        with gr.Tabs() as tabs:
            # ---------------- Try it
            with gr.Tab("Try it", id="try"):
                # Example tables sit full width above the form, so all their columns fit without scrolling
                # sideways. They are rendered here and wired to the inputs once those exist (below).
                demo_box = gr.Accordion("Demo: 2 the model gets right, 3 it gets wrong", open=False,
                                        elem_classes="cs-ex-demo")
                examples_box = gr.Accordion("Examples from our test set: one per tone, then sarcasm", open=False,
                                            elem_classes="cs-ex-tones")
                with gr.Row(equal_height=False):
                    with gr.Column(scale=6):
                        last = gr.Textbox(
                            label="Customer's last message (required)",
                            placeholder="e.g. Still no refund after two weeks. This is ridiculous.",
                            lines=3, max_length=MAX_CHARS,
                        )
                        with gr.Accordion("Earlier conversation (optional, improves context)", open=False):
                            ctx = gr.Textbox(
                                label="Earlier conversation", show_label=False, lines=4,
                                placeholder="[customer] - My order never arrived | [agent] - Sorry! Please DM us your order number.",
                                info="One turn after another, each starting with [customer] - or [agent] - and separated by |",
                            )
                        with gr.Row():
                            clear_btn = gr.ClearButton([last, ctx], value="Clear")
                            go = gr.Button("Classify tone", variant="primary")
                        preview = gr.HTML(chat_html("", ""), elem_id="cs-preview")
                    with gr.Column(scale=5):
                        card = gr.HTML(EMPTY_RESULT)
                        why_btn = gr.Button("🔍 Why this label? Explain it word by word →",
                                            variant="secondary", elem_id="cs-why-btn")
                        bars = gr.Label(label="Probability for each tone", num_top_classes=5)
                        compare = gr.HTML()
                demo_result = gr.Textbox(label="Result on our test set", visible=False)
                with demo_box:
                    demo_ex = gr.Examples(demo_examples(), [demo_result, last, ctx],
                                          label="Real test conversations: click one, then Classify tone")
                with examples_box:
                    tone_ex = gr.Examples(load_examples(), [last, ctx], label="Click one, then Classify tone")
                # Picking a row closes its section and scrolls to the conversation preview under the form.
                for ex, box in ((demo_ex, demo_box), (tone_ex, examples_box)):
                    ex.dataset.click(lambda: gr.Accordion(open=False), None, box, js=SCROLL_TO_PREVIEW_JS,
                                     queue=False, api_visibility="private")
                for comp in (last, ctx):
                    comp.change(chat_html, [ctx, last], preview, queue=False, api_visibility="private")
                clear_btn.add([bars, compare])
                clear_btn.click(lambda: EMPTY_RESULT, None, card, api_visibility="private")
                go.click(try_classify, [last, ctx], [card, bars, compare], api_name="classify")
                last.submit(try_classify, [last, ctx], [card, bars, compare], api_visibility="private")

            # ---------------- Why this label
            with gr.Tab("Why this label?", id="why"):
                gr.Markdown("**Which words made the model choose this tone?** We find out by deleting one word at a time "
                            "and asking the model again: if the score for the tone drops, that word was evidence for it. "
                            "Pick another tone below to see why the model did *not* choose it.")
                # Full width above the form, like the Try it examples, so the table needs no sideways scroll.
                w_examples_box = gr.Accordion("Demo-tour conversations: click one, then Explain", open=False,
                                             elem_classes="cs-ex-demo")
                with gr.Row(equal_height=False):
                    with gr.Column(scale=4, elem_id="cs-why-form"):
                        w_last = gr.Textbox(label="Customer's last message (required)", lines=3, max_length=MAX_CHARS)
                        w_ctx = gr.Textbox(label="Earlier conversation (optional)", lines=3,
                                           placeholder="[customer] - ... | [agent] - ...")
                        w_go = gr.Button("Explain", variant="primary")
                        w_tone = gr.Radio([PREDICTED] + [v[0] for v in TONES.values()], value=PREDICTED,
                                          label="Explain which tone?")
                    with gr.Column(scale=7):
                        w_out = gr.HTML(render_explanation(None, PREDICTED))
                with w_examples_box:
                    w_ex = gr.Examples([[t["last"], t["context"]] for t in TOUR], [w_last, w_ctx],
                                       label="Demo-tour conversations")
                # Picking a row closes the section and scrolls to the form, ready for Explain.
                w_ex.dataset.click(lambda: gr.Accordion(open=False), None, w_examples_box, js=SCROLL_TO_EXPLAIN_JS,
                                   queue=False, api_visibility="private")
                w_state = gr.State(None)
                w_go.click(explain, [w_last, w_ctx], [w_state, w_out], api_visibility="private").then(
                    lambda: PREDICTED, None, w_tone, api_visibility="private")
                w_tone.change(render_explanation, [w_state, w_tone], w_out, api_visibility="private")
                why_btn.click(lambda a, b: (a, b, gr.Tabs(selected="why")), [last, ctx], [w_last, w_ctx, tabs],
                              api_visibility="private").then(
                    explain, [w_last, w_ctx], [w_state, w_out], api_visibility="private").then(
                    lambda: PREDICTED, None, w_tone, api_visibility="private")

            # ---------------- Demo tour
            with gr.Tab("Demo tour"):
                gr.Markdown("Five real conversations from our **held-out test set** (earlier turns shortened to fit the screen). "
                            "The model never saw them in training. "
                            "Each one shows what our annotators said and what the model says, live.")
                step = gr.State(0)
                with gr.Row():
                    btns = [gr.Button(s["title"], size="sm",
                                      variant="secondary") for s in TOUR]
                with gr.Row(equal_height=False):
                    with gr.Column(scale=6):
                        t_title = gr.Markdown()
                        t_chat = gr.HTML()
                        t_notes = gr.HTML()
                    with gr.Column(scale=5):
                        t_run = gr.Button("Run the model", variant="primary")
                        t_card = gr.HTML()
                        t_why = gr.Button("🔍 Why this label? Explain it word by word →",
                                          variant="secondary", elem_classes="cs-why-btn")
                        t_bars = gr.Label(label="Probability for each tone", num_top_classes=5)
                outs = [step, t_title, t_chat, t_card, t_bars, t_notes]
                for i, b in enumerate(btns):
                    b.click(lambda i=i: load_tour(i), None, outs, api_visibility="private")
                t_run.click(run_tour, step, [t_card, t_bars], api_visibility="private")
                demo.load(lambda: load_tour(0), None, outs, api_visibility="private")
                # Open the current step on the Why this label? tab and explain it straight away.
                t_why.click(lambda i: (TOUR[i]["last"], TOUR[i]["context"], gr.Tabs(selected="why")), step,
                            [w_last, w_ctx, tabs], api_visibility="private").then(
                    explain, [w_last, w_ctx], [w_state, w_out], api_visibility="private").then(
                    lambda: PREDICTED, None, w_tone, api_visibility="private")

            # ---------------- Dataset explorer
            with gr.Tab("Dataset", id="data") as data_tab:
                d_overview = gr.HTML('<div class="cs-empty">Loading the dataset...</div>')
                with gr.Row():
                    d_split = gr.Radio(list(SPLITS), value="Test", label="Split")
                    d_tone = gr.Dropdown([ALL_TONES] + LABELS, value=ALL_TONES, label="Annotators' tone")
                    d_result = gr.Radio(RESULT_FILTERS, value="All", label="Model result (test only)")
                    d_query = gr.Textbox(label="Search the conversation", placeholder="e.g. refund, prime, manager")
                d_note = gr.Markdown()
                with gr.Row(equal_height=False):
                    with gr.Column(scale=7):
                        d_table = gr.Dataframe(interactive=False, wrap=True, max_height=520)
                    with gr.Column(scale=4):
                        d_view = gr.HTML('<div class="cs-empty">Click a row to read the conversation.</div>')
                        d_open = gr.Button("Open in Try it", variant="primary", interactive=False)
                d_picked = gr.State(None)
                filters = [d_split, d_tone, d_query, d_result]
                d_split.change(lambda s: gr.update(interactive=s == "Test", value="All"), d_split, d_result,
                               api_visibility="private")
                for comp in (d_split, d_tone, d_result):
                    comp.change(browse, filters, [d_table, d_note], api_visibility="private")
                d_query.change(browse, filters, [d_table, d_note], api_visibility="private")
                data_tab.select(lambda: overview_html(), None, d_overview, api_visibility="private").then(
                    browse, filters, [d_table, d_note], api_visibility="private")
                d_table.select(show_row, d_split, [d_view, d_picked, d_open], api_visibility="private")
                d_open.click(open_in_try, d_picked, [last, ctx, tabs], api_visibility="private")

            # ---------------- Models & leaderboard
            with gr.Tab("Models & leaderboard", id="models"):
                gr.HTML(deployed_model_html())
                gr.HTML(candidates_html())
                gr.HTML(leaderboard_html())

            # ---------------- How it works
            with gr.Tab("How it works"):
                gr.HTML(pipeline_html())
                gr.HTML(tones_html())
                gr.Markdown(f"""
### Where the labels come from
506 real AmazonHelp conversations from Twitter (2017) were labeled by our annotators
(7 students, ARI 410/510, UM-Flint, Team 9) following our written guidelines. Most conversations (476) were labeled by
one annotator. The 30 that every annotator labeled got their final label from a weighted vote, giving more weight to
annotators who agreed more with the others. Agreement between annotators on those 30 was
moderate (Krippendorff's alpha 0.43): the tones overlap, so people disagree too. The model was trained on 405 of them
and tested on the other 101. Browse them all in the **Dataset** tab.

### How to read the confidence
The confidence is the model's probability for its top tone. We checked how often the answer was right at each level,
on the 101 test conversations:

| Confidence | Test conversations | Right | What to do |
|---|---|---|---|
| **80% or more** (High) | 13 | 77%, about 3 in 4 | Usually safe to trust |
| **50–80%** (Medium) | 35 | 46%, about half | Check the runner-up tone too |
| **under 50%** (Low) | 53 | 36%, about 1 in 3 | Treat it as a toss-up between the top two |

Most predictions are Medium or Low, so the confidence and the runner-up matter as much as the top answer.

### Speed and cost
One prediction takes about **0.4 s** on the deployed server's CPU (median over the 101 test conversations).
A server that has been idle for a while needs a few extra seconds for the first request. There is no API key
and no cost per prediction: the model runs inside the app.

### Use it from code
Every page of this app is also an API (see **Use via API** at the bottom of the page). The `/predict`
endpoint returns plain JSON:
```python
from gradio_client import Client

client = Client("{APP_URL}")
result = client.predict(
    "I want a refund today or I'm cancelling Prime.",   # customer's last message
    "[customer] - I was charged twice | [agent] - Please fill this form: [link]",  # earlier turns, or ""
    api_name="/predict",
)
print(result["tone"], result["confidence"])   # e.g. Escalatory or requesting immediate resolution 0.6
print(result["probabilities"])                # all five tones
```
""")

            # ---------------- Limitations
            with gr.Tab("Limitations"):
                rec = "\n".join(
                    f"| {TONES[k][2]} {TONES[k][0]} | {c} / {n} | {c / n:.0%} |" for k, (c, n) in RECALL.items()
                )
                gr.Markdown(f"""
### How often each tone is caught (test set, live model)
| Annotators said | Model agreed | Recall |
|---|---|---|
{rec}

**Overall:** accuracy {LIVE_ACCURACY:.0%}, macro F1 {LIVE_MACRO_F1:.2f}. For comparison, our seven annotators only
agreed moderately with each other (Krippendorff's alpha 0.43): the task is hard for people too.

### Where it goes wrong
- **"Thanks" means Appreciative.** Polite messages that still ask for help are often labeled Appreciative.
- **Frustrated is under-detected.** Strong complaints are pushed to Escalatory; mild ones to Neutral or Help-seeking.
- **Neutral is rarely predicted.** Factual updates are read as questions.
- **Sarcasm** ("great job losing my package again") relies on context the model only partly uses.

### Data and responsible use
Trained on 405 AmazonHelp Twitter conversations from 2017 (English, plus Spanish machine-translated to English),
labeled by 7 student annotators (ARI 410/510, UM-Flint, Team 9). One brand, one platform, one year: expect weaker
results on other companies, channels or slang. **Do not** use it to make decisions about individual customers or
staff without a human review. Conversations may contain offensive language written by real customers.
""")
    return demo


if __name__ == "__main__":
    # Load the model and run one prediction before accepting requests, so no visitor waits for it.
    get_classifier().predict("Thanks for the quick help!", "")
    build().launch(
        server_name="0.0.0.0",
        server_port=int(os.environ.get("PORT", 7860)),
        # Field labels ("Customer's last message", "Probability for each tone") in a quiet slate, so the
        # amber accent is kept for the main buttons.
        theme=gr.themes.Soft(primary_hue="amber", text_size=gr.themes.sizes.text_lg).set(
            block_title_background_fill="#334155", block_title_background_fill_dark="#334155",
            block_title_text_color="#f1f5f9", block_title_text_color_dark="#f1f5f9",
            block_label_background_fill="#334155", block_label_background_fill_dark="#334155",
            block_label_text_color="#f1f5f9", block_label_text_color_dark="#f1f5f9",
        ),
        css=CSS,
    )
