"""Score every submitted run on the full test set and build the leaderboard.

Inputs:

* ``--solution``: the Kaggle answer key (``id,label,Usage``; ``Usage`` is
  ``Public`` or ``Private``). Kept out of git.
* ``--runs``: a CSV with one row per submitted run and the columns
  ``participant,run_id,description,file``. ``file`` is the submission CSV
  (``id,label``), relative to the repository root.

Our own baselines and models are listed in the same runs file, with
``participant`` set to ``Team 9 (host)``.

Writes ``outputs/phase3/leaderboard_full_test.csv`` (macro F1 on all 101 test
conversations, plus the public and private halves and accuracy) and
``outputs/phase3/test_item_errors.csv`` (for every test conversation, how many
participant runs got it wrong), which ``error_analysis.py`` reads.

Run from the repository root::

    python src/phase3/score_submissions.py --solution competition/private/kaggle_upload/solution.csv \
        --runs competition/phase3/runs.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

REPO_ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = REPO_ROOT / "outputs" / "phase3"
HOST = "Team 9 (host)"


def read_submission(path: Path, ids: pd.Series) -> pd.Series:
    sub = pd.read_csv(path, dtype=str)
    sub.columns = [c.strip().lower() for c in sub.columns]
    if not {"id", "label"} <= set(sub.columns):
        raise ValueError(f"{path} must have id and label columns, has {list(sub.columns)}")
    sub = sub.drop_duplicates("id").set_index("id")["label"].str.strip()
    missing = set(ids) - set(sub.index)
    if missing:
        raise ValueError(f"{path} is missing {len(missing)} test ids")
    return sub.reindex(ids).astype(float).astype(int)


def macro_f1(y_true, y_pred) -> float:
    return f1_score(y_true, y_pred, labels=[1, 2, 3, 4, 5], average="macro", zero_division=0)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--solution", type=Path, required=True)
    parser.add_argument("--runs", type=Path, required=True)
    args = parser.parse_args()

    solution = pd.read_csv(args.solution, dtype=str)
    ids, y = solution["id"], solution["label"].astype(int).to_numpy()
    public = (solution["Usage"] == "Public").to_numpy()
    runs = pd.read_csv(args.runs, dtype=str, keep_default_na=False)

    rows, wrong = [], pd.DataFrame({"id": ids, "label": y})
    for run in runs.itertuples():
        pred = read_submission(REPO_ROOT / run.file, ids).to_numpy()
        rows.append({
            "participant": run.participant, "run_id": run.run_id, "description": run.description,
            "macro_f1_full_test": macro_f1(y, pred),
            "macro_f1_public": macro_f1(y[public], pred[public]),
            "macro_f1_private": macro_f1(y[~public], pred[~public]),
            "accuracy_full_test": accuracy_score(y, pred),
        })
        wrong[f"{run.participant} | {run.run_id}"] = (pred != y).astype(int)

    board = pd.DataFrame(rows).sort_values("macro_f1_full_test", ascending=False).reset_index(drop=True)
    board.insert(0, "rank", range(1, len(board) + 1))
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    board.round(4).to_csv(OUT_DIR / "leaderboard_full_test.csv", index=False)

    participant_cols = [c for c in wrong.columns[2:] if not c.startswith(HOST)]
    wrong["participant_runs"] = len(participant_cols)
    wrong["participant_runs_wrong"] = wrong[participant_cols].sum(axis=1)
    wrong["share_wrong"] = wrong["participant_runs_wrong"] / max(1, len(participant_cols))
    wrong.to_csv(OUT_DIR / "test_item_errors.csv", index=False)

    pd.set_option("display.width", 200)
    print(board.drop(columns=["description"]).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
