"""Compare candidate approaches on the validation set, plus their practical costs.

Candidates (trained on train.csv only and scored on validation.csv; this is the
comparison the choice of approach was based on):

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

With ``--solution`` (the Kaggle answer key, kept out of git) it also reports
test macro F1 and accuracy on the 101 test conversations. For that, the two
scikit-learn candidates are refit on train + validation, the fine-tuned score
comes from the final model's predictions (``predict_test.py``) and the Claude
score from its saved test predictions. The test scores were computed after the
approach was chosen.

Writes ``outputs/phase3/candidates_validation.csv``. Run from the repository
root after the two scripts above::

    python src/phase3/compare_candidates.py --solution competition/private/kaggle_upload/solution.csv
"""

from __future__ import annotations

import argparse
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


def fit_tfidf_lr(train):
    last_vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=1)
    conv_vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=1)
    x_train = hstack([last_vec.fit_transform(train.last_customer_message), conv_vec.fit_transform(train.conversation)]).tocsr()
    clf = LogisticRegression(C=0.25, class_weight="balanced", max_iter=5000, random_state=SEED).fit(x_train, labels(train))

    def predict(rows):
        x = hstack([last_vec.transform(rows.last_customer_message), conv_vec.transform(rows.conversation)]).tocsr()
        return clf.predict(x)

    return predict, clf, last_vec, conv_vec


def tfidf_lr(train, val, test=None):
    predict, clf, last_vec, conv_vec = fit_tfidf_lr(train)
    pred = predict(val)
    test_pred = fit_tfidf_lr(pd.concat([train, val]))[0](test) if test is not None else None
    seconds = median_seconds(lambda i: predict(val.iloc[[i]]), list(range(LATENCY_ITEMS)))
    n_params = clf.coef_.size + len(last_vec.vocabulary_) + len(conv_vec.vocabulary_)
    return pred, test_pred, seconds, n_params * 8 / 1e6  # float64 weights + idf values


def twitter_roberta_frozen_lr(train, val, test=None):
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

    def new_clf():
        return LogisticRegression(C=1.0, class_weight="balanced", max_iter=5000, random_state=SEED)

    x_train, x_val = embed(list(train.last_customer_message)), embed(list(val.last_customer_message))
    clf = new_clf().fit(x_train, labels(train))
    pred = clf.predict(x_val)
    test_pred = None
    if test is not None:
        refit = new_clf().fit(np.concatenate([x_train, x_val]), np.concatenate([labels(train), labels(val)]))
        test_pred = refit.predict(embed(list(test.last_customer_message)))
    seconds = median_seconds(lambda i: clf.predict(embed([val.last_customer_message.iloc[i]])), list(range(LATENCY_ITEMS)))
    return pred, test_pred, seconds


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--solution", type=Path, help="Kaggle answer key; adds the test columns")
    args = parser.parse_args()

    torch.manual_seed(SEED)
    train, val = load("train"), load("validation")
    y_val = labels(val)
    test, y_test = None, None
    if args.solution:
        test = load("test")
        key = pd.read_csv(args.solution, dtype=str).set_index("id")["label"].astype(int)
        y_test = key.reindex(test["id"]).to_numpy() - 1
    rows = []

    def test_scores(test_pred):
        if test_pred is None or y_test is None:
            return {"test_macro_f1": None, "test_accuracy": None}
        return {"test_macro_f1": round(f1_score(y_test, test_pred, average="macro"), 4),
                "test_accuracy": round(accuracy_score(y_test, test_pred), 4)}

    def saved_test_predictions(path: Path):
        if y_test is None or not path.exists():
            return None
        saved = pd.read_csv(path, dtype={"id": str}).set_index("id")["label"].astype(int)
        return saved.reindex(test["id"]).to_numpy() - 1

    def add(name, description, pred, test_pred, seconds, size_mb, paid_api, note=""):
        rows.append({
            "candidate": name, "description": description,
            "validation_macro_f1": round(f1_score(y_val, pred, average="macro"), 4),
            "validation_accuracy": round(accuracy_score(y_val, pred), 4),
            **test_scores(test_pred),
            "seconds_per_prediction_cpu": round(seconds, 4), "model_size_mb": round(size_mb, 1),
            "needs_paid_api": paid_api, "note": note,
        })

    pred, test_pred, seconds, size = tfidf_lr(train, val, test)
    add("tfidf_lr", "Team Phase 2a baseline: word TF-IDF (last message + conversation) + logistic regression",
        pred, test_pred, seconds, size, False)

    pred, test_pred, seconds = twitter_roberta_frozen_lr(train, val, test)
    add("twitter_roberta_frozen_lr", "Frozen Twitter-RoBERTa embeddings of the last message + logistic regression (idea: Aseel Salameh)",
        pred, test_pred, seconds, 499.0, False)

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
        **test_scores(saved_test_predictions(
            REPO_ROOT / "competition" / "phase3" / "submissions" / "team9_twitter_roberta_finetuned.csv")),
        "seconds_per_prediction_cpu": round(seconds, 4), "model_size_mb": round(size, 1), "needs_paid_api": False,
        "note": f"best of epochs 1-{len(epochs)} (epoch {int(best.epoch)}); test score is the final model, trained on train + validation",
    })

    claude = pd.read_csv(REPO_ROOT / "baselines" / "llm_claude" / "predictions_validation.csv", dtype={"id": str})
    claude = claude.set_index("id").reindex(val["id"])
    add("claude_zero_shot", "Claude Opus 5.5, zero-shot, team prompt, one API call per conversation",
        claude.label.to_numpy() - 1,
        saved_test_predictions(REPO_ROOT / "baselines" / "llm_claude" / "predictions_test.csv"),
        float(claude.seconds.median()), 0.0, True,
        note=f"about {claude.input_tokens.mean():.0f} input + {claude.output_tokens.mean():.0f} output tokens per call")

    table = pd.DataFrame(rows)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUT_DIR / "candidates_validation.csv", index=False)
    pd.set_option("display.width", 220)
    print(table.drop(columns=["description", "note"]).to_string(index=False))


if __name__ == "__main__":
    main()
