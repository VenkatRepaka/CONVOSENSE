"""Shared input formatting and prediction for the ConvoSense tone model.

The training scripts in ``src/phase3/`` and the Gradio app both import this
file, so a conversation is turned into model input the same way in both
places.

The model reads two text segments:

1. the customer's last message (the part the label describes), and
2. the end of the earlier conversation, as context.

When the input is longer than the model's limit, the oldest part of the
context is cut first.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass

import numpy as np

# Kaggle label number -> tone name. Same order as competition/kaggle_upload/label_map.csv.
LABELS = [
    "Appreciative or positive",
    "Neutral or informational",
    "Help-seeking or asking a question",
    "Frustrated or complaining",
    "Escalatory or requesting immediate resolution",
]
LABEL_TO_ID = {name: i for i, name in enumerate(LABELS)}

BASE_MODEL = "cardiffnlp/twitter-roberta-base-sentiment-latest"
MAX_TOKENS = 256          # model input limit used in training and in the app
CONTEXT_CHARS = 1000      # keep at most this many characters of earlier conversation

_TURN_PREFIX = re.compile(r"^\s*\[(customer|agent)\]\s*-\s*", re.IGNORECASE)


def strip_prefix(text: str) -> str:
    """Remove a leading ``[customer] - `` or ``[agent] - `` marker."""
    return _TURN_PREFIX.sub("", text or "").strip()


def split_context(conversation: str, last_customer_message: str) -> str:
    """Return the part of ``conversation`` before the last customer message.

    In the dataset, ``conversation`` contains every turn, and the last customer
    message is one of them (agent replies can follow it). The context the model
    sees is everything before that message, which is what a reader has seen
    when they reach it.
    """
    conversation = conversation or ""
    last = (last_customer_message or "").strip()
    position = conversation.rfind(last) if last else -1
    context = conversation[:position] if position > 0 else conversation
    return context.strip().rstrip("|").strip()


def format_pair(last_message: str, context: str) -> tuple[str, str]:
    """Build the two text segments the model reads."""
    last_message = strip_prefix(last_message)
    context = (context or "").strip()
    if len(context) > CONTEXT_CHARS:
        context = "..." + context[-CONTEXT_CHARS:]
    return last_message, context


def encode(tokenizer, pairs: list[tuple[str, str]]):
    """Tokenize (last message, context) pairs the same way for training and prediction.

    Truncation removes tokens from the left, so when a pair is too long the
    oldest part of the context goes first and the turns just before the last
    message are kept.
    """
    tokenizer.truncation_side = "left"
    return tokenizer(
        [a for a, _ in pairs], [b for _, b in pairs],
        truncation="longest_first", max_length=MAX_TOKENS,
        padding=True, return_tensors="pt",
    )


@dataclass
class Prediction:
    label: str
    confidence: float
    probabilities: dict[str, float]
    seconds: float


class ToneClassifier:
    """Load the fine-tuned model and predict the tone of a last customer message."""

    def __init__(self, model_id: str, device: str = "cpu"):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self._torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_id).to(device)
        self.model.eval()
        self.device = device

    def predict_proba(self, last_messages: list[str], contexts: list[str], batch_size: int = 16) -> np.ndarray:
        pairs = [format_pair(m, c) for m, c in zip(last_messages, contexts)]
        out = []
        with self._torch.no_grad():
            for start in range(0, len(pairs), batch_size):
                chunk = pairs[start:start + batch_size]
                enc = encode(self.tokenizer, chunk).to(self.device)
                logits = self.model(**enc).logits
                out.append(self._torch.softmax(logits, dim=-1).cpu().numpy())
        return np.concatenate(out) if out else np.zeros((0, len(LABELS)))

    def predict(self, last_message: str, context: str = "") -> Prediction:
        start = time.perf_counter()
        probs = self.predict_proba([last_message], [context])[0]
        seconds = time.perf_counter() - start
        best = int(probs.argmax())
        return Prediction(
            label=LABELS[best],
            confidence=float(probs[best]),
            probabilities={LABELS[i]: float(p) for i, p in enumerate(probs)},
            seconds=seconds,
        )
