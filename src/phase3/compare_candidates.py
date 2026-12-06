"""Compare candidate approaches on the validation set, plus their practical costs.

Candidates (all trained on train.csv only, scored on validation.csv):

* ``tfidf_lr``: the team's Phase 2a baseline. Word 1-2 gram TF-IDF on the last
  message and on the whole conversation, logistic regression (C=0.25, balanced).
* ``twitter_roberta_frozen_lr``: Aseel Salameh's Phase 2b run3 idea. Frozen
  Twitter-RoBERTa sentiment model as a feature extractor (mean of the last
  hidden layer over the last message), then balanced logistic regression.
* ``twitter_roberta_finetuned``: Khurram Shafique's Phase 2b run3 idea,
  fine-tuned end to end (scores come from ``train_tone_model.py --mode select``).
* ``claude_zero_shot``: Claude Opus 5.5 with the team prompt
  (scores come from ``llm_baseline_claude.py``).

Practical criteria: seconds for one prediction on a CPU (median over 30
validation items, one at a time, after one warm-up call), size of the model
files, and whether it needs a paid API.

Writes ``outputs/phase3/candidates_validation.csv``. Run from the repository
root after the two scripts above::

    python src/phase3/compare_candidates.py
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from transformers import AutoModel, AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "app"))
from convosense_tone import BASE_MODEL, LABEL_TO_ID, ToneClassifier, split_context, strip_prefix  # noqa: E402

DATA_DIR = REPO_ROOT / "competition" / "participant"
OUT_DIR = REPO_ROOT / "outputs" / "phase3"
SEED = 42
LATENCY_ITEMS = 30


def load(name: str) -> pd.DataFrame:
    return pd.read_csv(DATA_DIR / f"{name}.csv", dtype=str, keep_default_na=False)


def labels(df: pd.DataFrame) -> np.ndarray:
    return np.array([LABEL_TO_ID[x] for x in df["label"]])


def median_seconds(fn, items) -> float:
    fn(items[0])  # warm-up
    times = []
    for item in items:
        start = time.perf_counter()
        fn(item)
        times.append(time.perf_counter() - start)
    return float(np.median(times))


def folder_mb(path: Path) -> float:
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file()) / 1e6


def tfidf_lr(train, val):
    last_vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=1)
    conv_vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=1)
    x_train = hstack([last_vec.fit_transform(train.last_customer_message), conv_vec.fit_transform(train.conversation)]).tocsr()
    clf = LogisticRegression(C=0.25, class_weight="balanced", max_iter=5000, random_state=SEED).fit(x_train, labels(train))

    def predict(rows):
        x = hstack([last_vec.transform(rows.last_customer_message), conv_vec.transform(rows.conversation)]).tocsr()
        return clf.predict(x)

    pred = predict(val)
    seconds = median_seconds(lambda i: predict(val.iloc[[i]]), list(range(LATENCY_ITEMS)))
    n_params = clf.coef_.size + len(last_vec.vocabulary_) + len(conv_vec.vocabulary_)
    return pred, seconds, n_params * 8 / 1e6  # float64 weights + idf values


def twitter_roberta_frozen_lr(train, val):
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    encoder = AutoModel.from_pretrained(BASE_MODEL).eval()

    def embed(texts):
        out = []
        with torch.no_grad():
            for start in range(0, len(texts), 32):
                enc = tokenizer([strip_prefix(t) for t in texts[start:start + 32]], truncation=True,
                                max_length=128, padding=True, return_tensors="pt")
                hidden = encoder(**enc).last_hidden_state
                mask = enc["attention_mask"].unsqueeze(-1)
                out.append(((hidden * mask).sum(1) / mask.sum(1)).numpy())
        return np.concatenate(out)

    clf = LogisticRegression(C=1.0, class_weight="balanced", max_iter=5000, random_state=SEED)
    clf.fit(embed(list(train.last_customer_message)), labels(train))
    pred = clf.predict(embed(list(val.last_customer_message)))
    seconds = median_seconds(lambda i: clf.predict(embed([val.last_customer_message.iloc[i]])), list(range(LATENCY_ITEMS)))
    return pred, seconds


def main() -> None:
    torch.manual_seed(SEED)
    train, val = load("train"), load("validation")
    y_val = labels(val)
    rows = []

    def add(name, description, pred, seconds, size_mb, paid_api, note=""):
        rows.append({
            "candidate": name, "description": description,
            "validation_macro_f1": round(f1_score(y_val, pred, average="macro"), 4),
            "validation_accuracy": round(accuracy_score(y_val, pred), 4),
            "seconds_per_prediction_cpu": round(seconds, 4), "model_size_mb": round(size_mb, 1),
            "needs_paid_api": paid_api, "note": note,
        })

    pred, seconds, size = tfidf_lr(train, val)
    add("tfidf_lr", "Team Phase 2a baseline: word TF-IDF (last message + conversation) + logistic regression", pred, seconds, size, False)

    pred, seconds = twitter_roberta_frozen_lr(train, val)
    add("twitter_roberta_frozen_lr", "Frozen Twitter-RoBERTa embeddings of the last message + logistic regression (idea: Aseel Salameh)",
        pred, seconds, 499.0, False)

    epochs = pd.read_csv(OUT_DIR / "finetune_epochs.csv")
    final_model = REPO_ROOT / "models" / "convosense-tone-roberta"
    if final_model.exists():
        clf = ToneClassifier(str(final_model))
        items = [(val.last_customer_message.iloc[i], split_context(val.conversation.iloc[i], val.last_customer_message.iloc[i]))
                 for i in range(LATENCY_ITEMS)]
        seconds = median_seconds(lambda it: clf.predict(*it), items)
        size = folder_mb(final_model)
    else:
        seconds, size = float("nan"), float("nan")
    best = epochs.loc[epochs.validation_macro_f1.idxmax()]
    rows.append({
        "candidate": "twitter_roberta_finetuned",
        "description": "Twitter-RoBERTa fine-tuned end to end on last message + earlier conversation (idea: Khurram Shafique)",
        "validation_macro_f1": round(best.validation_macro_f1, 4), "validation_accuracy": round(best.validation_accuracy, 4),
        "seconds_per_prediction_cpu": round(seconds, 4), "model_size_mb": round(size, 1), "needs_paid_api": False,
        "note": f"best of epochs 1-{len(epochs)} (epoch {int(best.epoch)})",
    })

    claude = pd.read_csv(REPO_ROOT / "baselines" / "llm_claude" / "predictions_validation.csv", dtype={"id": str})
    claude = claude.set_index("id").reindex(val["id"])
    add("claude_zero_shot", "Claude Opus 5.5, zero-shot, team prompt, one API call per conversation",
        claude.label.to_numpy() - 1, float(claude.seconds.median()), 0.0, True,
        note=f"about {claude.input_tokens.mean():.0f} input + {claude.output_tokens.mean():.0f} output tokens per call")

    table = pd.DataFrame(rows)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUT_DIR / "candidates_validation.csv", index=False)
    print(table.drop(columns=["description"]).to_string(index=False))


if __name__ == "__main__":
    main()
