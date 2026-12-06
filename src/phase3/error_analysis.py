"""Find the test conversations that most submitted runs got wrong.

Reads ``outputs/phase3/test_item_errors.csv`` (written by
``score_submissions.py``) and the annotator labels in
``outputs/ground_truth_weighted_vote.csv`` / ``outputs/adjudication_disagreements.csv``
(local only, because they contain test labels).

Writes ``outputs/phase3/hardest_test_items.csv``: the conversations that at
least half of the participant runs got wrong, with their gold tone, the wrong
tone most runs chose, and whether the annotators disagreed on them. It also
prints a confusion summary: which gold tones the hard items have and which
tones they were mistaken for.

Run from the repository root::

    python src/phase3/error_analysis.py --runs competition/phase3/runs.csv
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "app"))
from convosense_tone import LABELS  # noqa: E402

OUT_DIR = REPO_ROOT / "outputs" / "phase3"
HOST = "Team 9 (host)"
HARD_SHARE = 0.5


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", type=Path, required=True)
    args = parser.parse_args()

    errors = pd.read_csv(OUT_DIR / "test_item_errors.csv", dtype={"id": str})
    test = pd.read_csv(REPO_ROOT / "competition" / "participant" / "test.csv", dtype=str, keep_default_na=False)
    runs = pd.read_csv(args.runs, dtype=str, keep_default_na=False)
    runs = runs[runs.participant != HOST]

    # Which wrong tone did the runs choose for each item?
    wrong_votes = {i: Counter() for i in errors["id"]}
    gold = dict(zip(errors["id"], errors["label"]))
    for run in runs.itertuples():
        sub = pd.read_csv(REPO_ROOT / run.file, dtype=str)
        sub.columns = [c.strip().lower() for c in sub.columns]
        for i, p in zip(sub["id"], sub["label"].astype(float).astype(int)):
            if i in gold and p != gold[i]:
                wrong_votes[i][p] += 1

    ground = pd.read_csv(REPO_ROOT / "outputs" / "ground_truth_weighted_vote.csv", dtype={"instance_id": str})
    ground = ground.set_index("instance_id")
    disagreements_path = REPO_ROOT / "outputs" / "adjudication_disagreements.csv"
    disagreed = set()
    if disagreements_path.exists():
        disagreed = set(pd.read_csv(disagreements_path, dtype=str).iloc[:, 0])

    hard = errors[errors["share_wrong"] >= HARD_SHARE].copy()
    hard["gold_tone"] = [LABELS[g - 1] for g in hard["label"]]
    hard["most_common_wrong_tone"] = [
        LABELS[wrong_votes[i].most_common(1)[0][0] - 1] if wrong_votes[i] else "" for i in hard["id"]
    ]
    hard["annotators"] = [int(ground.loc[i, "annotator_count"]) for i in hard["id"]]
    hard["annotators_disagreed"] = [i in disagreed for i in hard["id"]]
    text = test.set_index("id")
    hard["last_customer_message"] = [text.loc[i, "last_customer_message"] for i in hard["id"]]
    hard = hard.sort_values("share_wrong", ascending=False)
    cols = ["id", "gold_tone", "most_common_wrong_tone", "participant_runs_wrong", "participant_runs",
            "share_wrong", "annotators", "annotators_disagreed", "last_customer_message"]
    hard[cols].to_csv(OUT_DIR / "hardest_test_items.csv", index=False)

    print(f"{len(hard)} of {len(errors)} test conversations were missed by at least {HARD_SHARE:.0%} of "
          f"{int(errors['participant_runs'].iloc[0])} participant runs.")
    print("\nGold tone of the hard items:")
    print(hard["gold_tone"].value_counts().to_string())
    print("\nGold tone -> tone most runs chose instead:")
    print(hard.groupby(["gold_tone", "most_common_wrong_tone"]).size().sort_values(ascending=False).to_string())
    shared = hard[hard["annotators"] > 1]
    print(f"\nHard items labeled by several annotators: {len(shared)}; of these, with disagreement: "
          f"{int(shared['annotators_disagreed'].sum())}")
    all_by_share = errors.assign(single=[int(ground.loc[i, "annotator_count"]) == 1 for i in errors["id"]])
    print("\nMean share of runs wrong, single-annotator vs shared items:")
    print(all_by_share.groupby("single")["share_wrong"].mean().round(3).to_string())


if __name__ == "__main__":
    main()
