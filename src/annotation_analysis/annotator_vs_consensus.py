"""How well each annotator agrees with the consensus of the others.

On the shared conversations (the ones at least five annotators labeled), each
annotator is held out in turn:

1. Every shared conversation gets the reliability-weighted vote of the
   remaining annotators (weights from
   ``outputs/annotator_reliability_weights.csv``).
2. The held-out annotator's labels are scored against that vote with macro F1
   and accuracy.

The mean over annotators shows how consistent people are on this task; see
``docs/baselines_method.md``, "How annotators score against each other".

Needs the local ``annotation_submissions/`` folder, which is not in git
because it holds labels for test conversations. Run from the repository root
after ``determine_ground_truth.py`` (which writes the weights file):

    python src/annotation_analysis/annotator_vs_consensus.py

Writes ``outputs/annotator_vs_consensus.csv`` (scores only, no labels).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

try:  # imported as part of the package
    from .determine_ground_truth import (
        DEFAULT_OUTPUT_DIR,
        DEFAULT_SUBMISSIONS_DIR,
        build_annotator_label_matrix,
        load_primary_tone_annotations,
    )
except ImportError:  # run as a script
    from determine_ground_truth import (
        DEFAULT_OUTPUT_DIR,
        DEFAULT_SUBMISSIONS_DIR,
        build_annotator_label_matrix,
        load_primary_tone_annotations,
    )

# A conversation counts as shared when at least this many annotators labeled it
# (26 shared conversations have all seven, 4 have six).
MIN_ANNOTATORS = 5


def weighted_vote(labels: pd.Series, weights: pd.Series) -> str:
    """The label with the largest summed annotator weight.

    ``labels`` is indexed by annotator id. On an exact tie the label that
    sorts first wins, which keeps the result deterministic.
    """
    totals = labels.groupby(labels).apply(lambda votes: weights[votes.index].sum())
    return totals.idxmax()


def score_annotators_against_consensus(
    matrix: pd.DataFrame, weights: pd.Series, min_annotators: int = MIN_ANNOTATORS
) -> pd.DataFrame:
    """One row per annotator: items scored, macro F1 and accuracy against the others.

    Parameters
    ----------
    matrix:
        One row per conversation, one column per annotator, tone labels as
        values (output of ``build_annotator_label_matrix``).
    weights:
        Reliability weight per annotator id.
    min_annotators:
        Only conversations with at least this many labels are used.
    """
    shared = matrix[matrix.notna().sum(axis=1) >= min_annotators]
    rows = []
    for held_out in shared.columns:
        truth, predicted = [], []
        for _, row in shared.iterrows():
            if pd.isna(row[held_out]):
                continue
            others = row.drop(held_out).dropna()
            truth.append(weighted_vote(others, weights))
            predicted.append(row[held_out])
        rows.append({
            "annotator_id": held_out,
            "items": len(truth),
            "macro_f1": f1_score(truth, predicted, average="macro", zero_division=0),
            "accuracy": float(np.mean(np.array(truth) == np.array(predicted))),
        })
    return pd.DataFrame(rows)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--submissions", type=Path, default=DEFAULT_SUBMISSIONS_DIR,
                        help="folder of annotator submissions (default: annotation_submissions/)")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR,
                        help="where the weights are read and the scores are written (default: outputs/)")
    args = parser.parse_args(argv)

    matrix = build_annotator_label_matrix(load_primary_tone_annotations(args.submissions))
    weights = pd.read_csv(args.output_dir / "annotator_reliability_weights.csv").set_index(
        "annotator_id")["reliability_weight"]

    scores = score_annotators_against_consensus(matrix, weights)
    mean = {"annotator_id": "mean", "items": "",
            "macro_f1": scores["macro_f1"].mean(), "accuracy": scores["accuracy"].mean()}
    table = pd.concat([scores, pd.DataFrame([mean])], ignore_index=True)

    out = args.output_dir / "annotator_vs_consensus.csv"
    table.to_csv(out, index=False, float_format="%.3f")
    print(table.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
