"""Write the chosen model's predictions for the test set as a Kaggle-style submission.

Run from the repository root (``--model`` can be a local folder or a Hugging
Face model id)::

    python src/phase3/predict_test.py --model models/convosense-tone-roberta
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "app"))
from convosense_tone import ToneClassifier, split_context  # noqa: E402

OUT_FILE = REPO_ROOT / "competition" / "phase3" / "submissions" / "team9_twitter_roberta_finetuned.csv"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default=str(REPO_ROOT / "models" / "convosense-tone-roberta"))
    args = parser.parse_args()

    test = pd.read_csv(REPO_ROOT / "competition" / "participant" / "test.csv", dtype=str, keep_default_na=False)
    clf = ToneClassifier(args.model)
    contexts = [split_context(c, m) for c, m in zip(test.conversation, test.last_customer_message)]
    probs = clf.predict_proba(list(test.last_customer_message), contexts)
    out = pd.DataFrame({"id": test["id"], "label": probs.argmax(1) + 1, "confidence": probs.max(1).round(4)})
    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    out[["id", "label"]].to_csv(OUT_FILE, index=False)
    out.to_csv(OUT_FILE.with_name(OUT_FILE.stem + "_with_confidence.csv"), index=False)
    print(f"Wrote {OUT_FILE}")


if __name__ == "__main__":
    main()
