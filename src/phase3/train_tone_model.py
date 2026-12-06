"""Fine-tune Twitter-RoBERTa to classify the customer's tone.

This follows the approach of Khurram Shafique's Phase 2b run3 (fine-tune
``cardiffnlp/twitter-roberta-base-sentiment-latest`` end to end with
class-weighted cross-entropy), adapted to read the last customer message and
the earlier conversation as two segments.

Two modes:

``select``
    Train on ``train.csv`` and score ``validation.csv`` after every epoch.
    Writes ``outputs/phase3/finetune_epochs.csv``. Use it to pick the number
    of epochs.

``final``
    Train on train + validation for a fixed number of epochs and save the
    model and tokenizer to ``models/convosense-tone-roberta/``.

Run from the repository root::

    python src/phase3/train_tone_model.py --mode select --epochs 6
    python src/phase3/train_tone_model.py --mode final --epochs 4
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score
from sklearn.utils.class_weight import compute_class_weight
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "app"))
from convosense_tone import BASE_MODEL, LABEL_TO_ID, LABELS, encode, format_pair, split_context  # noqa: E402

DATA_DIR = REPO_ROOT / "competition" / "participant"
OUT_DIR = REPO_ROOT / "outputs" / "phase3"
MODEL_DIR = REPO_ROOT / "models" / "convosense-tone-roberta"

SEED = 42
LEARNING_RATE = 3e-5
BATCH_SIZE = 16
WEIGHT_DECAY = 0.01
WARMUP_SHARE = 0.1


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_split(name: str) -> pd.DataFrame:
    return pd.read_csv(DATA_DIR / f"{name}.csv", dtype=str, keep_default_na=False)


def to_pairs(df: pd.DataFrame) -> list[tuple[str, str]]:
    return [
        format_pair(last, split_context(conv, last))
        for conv, last in zip(df["conversation"], df["last_customer_message"])
    ]


def predict(model, tokenizer, pairs, batch_size: int = 32) -> np.ndarray:
    model.eval()
    probs = []
    with torch.no_grad():
        for start in range(0, len(pairs), batch_size):
            enc = encode(tokenizer, pairs[start:start + batch_size])
            probs.append(torch.softmax(model(**enc).logits, dim=-1).numpy())
    return np.concatenate(probs)


def train(train_df: pd.DataFrame, epochs: int, eval_df: pd.DataFrame | None = None):
    """Fine-tune the base model. Returns the model, tokenizer and per-epoch log."""
    set_seed(SEED)
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    model = AutoModelForSequenceClassification.from_pretrained(
        BASE_MODEL,
        num_labels=len(LABELS),
        id2label=dict(enumerate(LABELS)),
        label2id=LABEL_TO_ID,
        ignore_mismatched_sizes=True,  # the base model has a 3-way sentiment head
    )

    pairs = to_pairs(train_df)
    y = np.array([LABEL_TO_ID[label] for label in train_df["label"]])
    weights = compute_class_weight("balanced", classes=np.arange(len(LABELS)), y=y)
    loss_fn = torch.nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float))

    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    steps_per_epoch = (len(pairs) + BATCH_SIZE - 1) // BATCH_SIZE
    scheduler = get_linear_schedule_with_warmup(
        optimizer, int(WARMUP_SHARE * steps_per_epoch * epochs), steps_per_epoch * epochs
    )

    eval_pairs = to_pairs(eval_df) if eval_df is not None else None
    eval_y = np.array([LABEL_TO_ID[label] for label in eval_df["label"]]) if eval_df is not None else None
    log = []
    rng = np.random.default_rng(SEED)
    for epoch in range(1, epochs + 1):
        model.train()
        order = rng.permutation(len(pairs))
        started, total_loss = time.time(), 0.0
        for start in range(0, len(order), BATCH_SIZE):
            idx = order[start:start + BATCH_SIZE]
            enc = encode(tokenizer, [pairs[i] for i in idx])
            loss = loss_fn(model(**enc).logits, torch.tensor(y[idx]))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
            total_loss += loss.item() * len(idx)
        row = {"epoch": epoch, "train_loss": total_loss / len(pairs), "seconds": round(time.time() - started, 1)}
        if eval_pairs is not None:
            pred = predict(model, tokenizer, eval_pairs).argmax(1)
            row["validation_macro_f1"] = f1_score(eval_y, pred, average="macro")
            row["validation_accuracy"] = float((pred == eval_y).mean())
        log.append(row)
        print(json.dumps(row), flush=True)
    return model, tokenizer, log


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mode", choices=["select", "final"], required=True)
    parser.add_argument("--epochs", type=int, required=True)
    args = parser.parse_args()
    torch.set_num_threads(max(1, torch.get_num_threads()))
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    if args.mode == "select":
        _, _, log = train(load_split("train"), args.epochs, eval_df=load_split("validation"))
        pd.DataFrame(log).to_csv(OUT_DIR / "finetune_epochs.csv", index=False)
        print(f"Wrote {OUT_DIR / 'finetune_epochs.csv'}")
    else:
        data = pd.concat([load_split("train"), load_split("validation")], ignore_index=True)
        model, tokenizer, log = train(data, args.epochs)
        MODEL_DIR.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(MODEL_DIR)
        tokenizer.save_pretrained(MODEL_DIR)
        (MODEL_DIR / "training_log.json").write_text(json.dumps({
            "base_model": BASE_MODEL, "epochs": args.epochs, "learning_rate": LEARNING_RATE,
            "batch_size": BATCH_SIZE, "weight_decay": WEIGHT_DECAY, "warmup_share": WARMUP_SHARE,
            "seed": SEED, "train_rows": len(data), "log": log,
        }, indent=2))
        print(f"Saved model to {MODEL_DIR}")


if __name__ == "__main__":
    main()
