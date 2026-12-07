"""Find the test conversations that most runs got wrong, and check the annotation behind them.

Reads ``outputs/phase3/test_item_errors.csv`` (written by ``score_submissions.py``)
and the annotator labels in ``ground_truth_weighted_vote.csv`` and
``adjudication_disagreements.csv`` (local only, because they contain test labels;
pass their folder with ``--annotations``).

It uses the participant runs when their prediction files are available. Without
them it falls back to our own models (``host_model`` rows that cover the whole
test set) and says so.

Writes ``outputs/phase3/hardest_test_items.csv``: the conversations that at least
half of the runs got wrong, with their gold tone, the wrong tone most runs chose,
how many annotators labeled them and whether those annotators disagreed. It also
prints which gold tones the hard items have and how the error rate differs
between conversations labeled by one annotator and by several.

Run from the repository root::

    python src/phase3/error_analysis.py --solution competition/private/kaggle_upload/solution.csv \
        --runs competition/phase3/runs.csv --annotations outputs
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "app"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from convosense_tone import LABELS  # noqa: E402
from score_submissions import read_submission  # noqa: E402

OUT_DIR = REPO_ROOT / "outputs" / "phase3"
HARD_SHARE = 0.5


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--solution", type=Path, required=True)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--annotations", type=Path, default=REPO_ROOT / "outputs")
    args = parser.parse_args()

    errors = pd.read_csv(OUT_DIR / "test_item_errors.csv", dtype={"id": str}).set_index("id")
    gold = pd.read_csv(args.solution, dtype=str).set_index("id")["label"].astype(int)
    test = pd.read_csv(REPO_ROOT / "competition" / "participant" / "test.csv", dtype=str, keep_default_na=False)
    text = test.set_index("id")["last_customer_message"]
    runs = pd.read_csv(args.runs, dtype=str, keep_default_na=False)

    kind = "participant" if int(errors["participant_runs"].iloc[0]) > 0 else "host_model"
    cols = [c for c in errors.columns if c.startswith(f"{kind} | ")]
    who = "participant runs" if kind == "participant" else "of our own models (no participant prediction files yet)"
    print(f"Using {len(cols)} {who}.")
    share_wrong = errors[cols].mean(axis=1)

    # Which wrong tone did the runs choose for each conversation?
    wrong_votes = {i: Counter() for i in errors.index}
    for run in runs[(runs["type"] == kind) & (runs["file"] != "")].itertuples():
        pred = read_submission(REPO_ROOT / run.file)
        if len(pred) < len(gold):
            continue
        for i, p in pred.items():
            if p != gold[i]:
                wrong_votes[i][p] += 1

    ground = pd.read_csv(args.annotations / "ground_truth_weighted_vote.csv", dtype={"instance_id": str})
    annotators = ground.set_index("instance_id")["annotator_count"].astype(int).reindex(errors.index)
    disagreed = set(pd.read_csv(args.annotations / "adjudication_disagreements.csv", dtype=str)["instance_id"])

    table = pd.DataFrame({
        "gold_tone": [LABELS[g - 1] for g in gold.reindex(errors.index)],
        "most_common_wrong_tone": [LABELS[wrong_votes[i].most_common(1)[0][0] - 1] if wrong_votes[i] else ""
                                   for i in errors.index],
        "runs_wrong": errors[cols].sum(axis=1),
        "runs": len(cols),
        "share_wrong": share_wrong.round(3),
        "annotators": annotators,
        "annotators_disagreed": [i in disagreed for i in errors.index],
        "last_customer_message": text.reindex(errors.index),
    }, index=errors.index)
    hard = table[table["share_wrong"] >= HARD_SHARE].sort_values("share_wrong", ascending=False)
    hard.to_csv(OUT_DIR / "hardest_test_items.csv")

    everyone = table[table["runs_wrong"] == len(cols)]
    print(f"{len(hard)} of {len(table)} test conversations were missed by at least half of the runs; "
          f"{len(everyone)} were missed by all of them.")
    summary = pd.DataFrame({"test": table["gold_tone"].value_counts(), "missed_by_all": everyone["gold_tone"].value_counts()})
    summary = summary.fillna(0).astype(int)
    summary["share"] = (summary["missed_by_all"] / summary["test"]).round(2)
    print("\nGold tone of the conversations every run missed:")
    print(summary.to_string())
    print("\nGold tone -> tone most runs chose instead (conversations missed by at least half):")
    print(hard.groupby(["gold_tone", "most_common_wrong_tone"]).size().sort_values(ascending=False).head(8).to_string())

    several = table["annotators"] > 1
    print(f"\nLabeled by one annotator: {int((~several).sum())} conversations, mean share of runs wrong "
          f"{table.loc[~several, 'share_wrong'].mean():.2f}")
    print(f"Labeled by several annotators: {int(several.sum())} conversations "
          f"({int(table.loc[several, 'annotators_disagreed'].sum())} with disagreement), mean share of runs wrong "
          f"{table.loc[several, 'share_wrong'].mean():.2f}")
    print(f"Conversations every run missed that had several annotators: {int((everyone['annotators'] > 1).sum())}")
    print("\nThe conversations with several annotators:")
    print(table.loc[several, ["gold_tone", "runs_wrong", "runs", "annotators", "annotators_disagreed"]].to_string())


if __name__ == "__main__":
    main()
