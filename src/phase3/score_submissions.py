"""Score every submitted run on the test set and build the leaderboard.

Inputs:

* ``--solution``: the Kaggle answer key (``id,label,Usage``; ``Usage`` is
  ``Public`` or ``Private``). Kept out of git.
* ``--runs``: a CSV with one row per run and the columns
  ``participant,type,run_id,description,file,kaggle_public,kaggle_private,submitted``.

  * ``type`` is ``participant``, ``host_model`` (a trained or prompted model of
    ours) or ``host_baseline`` (majority and random).
  * ``file`` is the submission CSV (``id,label``; the label is a number from 1
    to 5 or a tone name), relative to the repository root. It may be empty.
  * ``kaggle_public`` and ``kaggle_private`` are the scores Kaggle computed for
    the run (from the host's "all scores" export). They may be empty.

For a run with a file, the script computes macro F1 on all test conversations
the file covers, on the public and private halves, and accuracy, and stops if
the two halves differ from Kaggle's numbers (so a wrong file cannot slip in).
For a run without a file, only Kaggle's two scores are available: macro F1 on
the full test set cannot be derived from the two halves, so that column stays
empty.

Writes ``outputs/phase3/leaderboard_full_test.csv``, the same table as Markdown
(``leaderboard_full_test.md``, pasted into the README and the dataset card) and
``outputs/phase3/test_item_errors.csv`` (for every test conversation, which
runs with a file got it wrong), which ``error_analysis.py`` reads.

Run from the repository root::

    python src/phase3/score_submissions.py --solution competition/private/kaggle_upload/solution.csv \
        --runs competition/phase3/runs.csv
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "app"))
from convosense_tone import LABELS  # noqa: E402

OUT_DIR = REPO_ROOT / "outputs" / "phase3"
NAME_TO_ID = {name: str(i) for i, name in enumerate(LABELS, start=1)}
TOLERANCE = 2e-5  # Kaggle's exports are truncated to five decimals


def read_submission(path: Path) -> pd.Series:
    """Return the predicted label (1 to 5) for every id in the file."""
    sub = pd.read_csv(path, dtype=str)
    sub.columns = [c.strip().lower() for c in sub.columns]
    if not {"id", "label"} <= set(sub.columns):
        raise ValueError(f"{path} must have id and label columns, has {list(sub.columns)}")
    labels = sub.drop_duplicates("id").set_index("id")["label"].str.strip().replace(NAME_TO_ID)
    return labels.astype(float).astype(int)


def macro_f1(y_true, y_pred) -> float:
    return f1_score(y_true, y_pred, labels=[1, 2, 3, 4, 5], average="macro", zero_division=0)


def as_float(text: str) -> float | None:
    return float(text) if text.strip() else None


def to_markdown(board: pd.DataFrame, n_test: int) -> str:
    def score(value) -> str:
        return "" if pd.isna(value) else f"{value:.3f}"

    lines = ["| Participant | Run | Approach | Full test (101) | Public (50) | Private (51) |",
             "| --- | --- | --- | ---: | ---: | ---: |"]
    for row in board.itertuples():
        full = score(row.macro_f1_full_test)
        if full and row.test_items_scored != n_test:
            full += f" (on {int(row.test_items_scored)})"
        cells = [row.participant, row.run_id, row.description, full, score(row.macro_f1_public),
                 score(row.macro_f1_private)]
        if row.type != "participant":
            cells = [f"*{c}*" if c else "" for c in cells]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--solution", type=Path, required=True)
    parser.add_argument("--runs", type=Path, required=True)
    args = parser.parse_args()

    solution = pd.read_csv(args.solution, dtype=str).set_index("id")
    gold = solution["label"].astype(int)
    public_ids = set(solution.index[solution["Usage"] == "Public"])
    runs = pd.read_csv(args.runs, dtype=str, keep_default_na=False)

    rows, wrong = [], pd.DataFrame({"id": gold.index, "label": gold.to_numpy()})
    for run in runs.itertuples():
        row = {
            "participant": run.participant, "type": run.type, "run_id": run.run_id,
            "description": run.description, "test_items_scored": None,
            "macro_f1_full_test": None, "accuracy_full_test": None,
            "macro_f1_public": as_float(run.kaggle_public), "macro_f1_private": as_float(run.kaggle_private),
            "source": "Kaggle score export (no prediction file)",
        }
        if run.file:
            pred = read_submission(REPO_ROOT / run.file)
            unknown = set(pred.index) - set(gold.index)
            if unknown:
                raise ValueError(f"{run.file} has {len(unknown)} ids that are not test ids")
            y = gold.reindex(pred.index)
            row["test_items_scored"] = len(pred)
            row["macro_f1_full_test"] = macro_f1(y, pred)
            row["accuracy_full_test"] = accuracy_score(y, pred)
            row["source"] = "scored from the prediction file"
            if len(pred) == len(gold):
                is_public = pred.index.isin(public_ids)
                halves = {"macro_f1_public": macro_f1(y[is_public], pred[is_public]),
                          "macro_f1_private": macro_f1(y[~is_public], pred[~is_public])}
                for name, value in halves.items():
                    if row[name] is not None and abs(row[name] - value) > TOLERANCE:
                        raise ValueError(f"{run.participant} {run.run_id}: {name} is {value:.5f} from the file "
                                         f"but {row[name]:.5f} on Kaggle. Is this the file that was submitted?")
                    row[name] = value
                column = f"{run.type} | {run.participant} | {run.run_id}"
                wrong[column] = (pred.reindex(gold.index).to_numpy() != gold.to_numpy()).astype(int)
        rows.append(row)

    board = pd.DataFrame(rows)
    full_test = board["test_items_scored"] == len(gold)
    complete = bool(full_test[board["type"] == "participant"].all())
    # Rank on the full test set once every participant run has a prediction file. Until then, rank on
    # the private half, which is the ranking Kaggle published and is available for every Kaggle run.
    sort_key = "macro_f1_full_test" if complete else "macro_f1_private"
    board["_key"] = board[sort_key].where(board[sort_key].notna(), board["macro_f1_full_test"])
    board = board.sort_values("_key", ascending=False).drop(columns="_key").reset_index(drop=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    board.round(4).to_csv(OUT_DIR / "leaderboard_full_test.csv", index=False)
    (OUT_DIR / "leaderboard_full_test.md").write_text(to_markdown(board, len(gold)), encoding="utf-8", newline="\n")

    for kind in ("participant", "host_model"):
        cols = [c for c in wrong.columns[2:] if c.startswith(f"{kind} | ")]
        wrong[f"{kind}_runs"] = len(cols)
        wrong[f"{kind}_runs_wrong"] = wrong[cols].sum(axis=1) if cols else 0
    wrong.to_csv(OUT_DIR / "test_item_errors.csv", index=False)

    pd.set_option("display.width", 220)
    print(f"Sorted by {sort_key}.")
    print(board.drop(columns=["description", "source", "type"]).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
