"""Upload the model, the Gradio app (as a Space) and the dataset to the Hugging Face Hub.

The token is read from the HF_TOKEN environment variable (on Windows, also
from the user's saved environment variables). It is never printed or written
to any file in the repository.

Run from the repository root::

    python src/phase3/upload_to_hub.py model
    python src/phase3/upload_to_hub.py space
    python src/phase3/upload_to_hub.py dataset --solution competition/private/kaggle_upload/solution.csv

Add ``--public`` to create new repositories as public (the default is private).
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
import tempfile
from pathlib import Path

import pandas as pd
from huggingface_hub import HfApi

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "app"))
from convosense_tone import LABELS  # noqa: E402

USER = "Lucifix"
MODEL_REPO = f"{USER}/convosense-tone-roberta"
SPACE_REPO = f"{USER}/convosense-tone"
DATASET_REPO = f"{USER}/convosense-customer-tone"


def get_token() -> str:
    token = os.environ.get("HF_TOKEN")
    if not token and sys.platform == "win32":
        import winreg
        try:
            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment") as key:
                token = winreg.QueryValueEx(key, "HF_TOKEN")[0]
        except OSError:
            token = None
    if not token:
        sys.exit("HF_TOKEN is not set. Create a write token at https://huggingface.co/settings/tokens.")
    return token


def upload_model(api: HfApi, private: bool) -> None:
    api.create_repo(MODEL_REPO, repo_type="model", private=private, exist_ok=True)
    folder = REPO_ROOT / "models" / "convosense-tone-roberta"
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        for f in folder.iterdir():
            shutil.copy2(f, tmp / f.name)
        shutil.copy2(REPO_ROOT / "docs" / "model_card.md", tmp / "README.md")
        api.upload_folder(folder_path=tmp, repo_id=MODEL_REPO, repo_type="model",
                          commit_message="Upload fine-tuned ConvoSense tone model and model card")
    print(f"https://huggingface.co/{MODEL_REPO}")


def upload_space(api: HfApi, private: bool, token: str) -> None:
    api.create_repo(SPACE_REPO, repo_type="space", space_sdk="gradio", private=private, exist_ok=True)
    api.upload_folder(folder_path=REPO_ROOT / "app", repo_id=SPACE_REPO, repo_type="space",
                      ignore_patterns=["__pycache__/*", "*.pyc"],
                      commit_message="Upload ConvoSense Gradio app")
    if api.model_info(MODEL_REPO).private:
        # A private model can only be downloaded with a token, so the Space gets it as a secret.
        api.add_space_secret(SPACE_REPO, "HF_TOKEN", token)
    print(f"https://huggingface.co/spaces/{SPACE_REPO}")


def upload_dataset(api: HfApi, private: bool, solution_csv: Path) -> None:
    participant = REPO_ROOT / "competition" / "participant"
    solution = pd.read_csv(solution_csv, dtype=str).set_index("id")
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        for split in ["train", "validation", "test"]:
            df = pd.read_csv(participant / f"{split}.csv", dtype=str, keep_default_na=False)
            # Every split needs the same columns, or the Hub cannot load them as one dataset.
            df["leaderboard"] = "none"
            if split == "test":
                df["label"] = [LABELS[int(solution.loc[i, "label"]) - 1] for i in df["id"]]
                df["leaderboard"] = [solution.loc[i, "Usage"].lower() for i in df["id"]]
            df.insert(df.columns.get_loc("label"), "tone", df["label"])
            df["label"] = [LABELS.index(t) + 1 for t in df["tone"]]
            df = df[["id", "conversation", "last_customer_message", "label", "tone", "leaderboard"]]
            df.to_csv(tmp / f"{split}.csv", index=False)
        shutil.copy2(REPO_ROOT / "docs" / "dataset_card.md", tmp / "README.md")
        shutil.copy2(REPO_ROOT / "Customer Tone Annotation Guidelines.md", tmp / "annotation_guidelines.md")
        api.create_repo(DATASET_REPO, repo_type="dataset", private=private, exist_ok=True)
        api.upload_folder(folder_path=tmp, repo_id=DATASET_REPO, repo_type="dataset",
                          commit_message="Upload ConvoSense dataset with all splits and labels")
    print(f"https://huggingface.co/datasets/{DATASET_REPO}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("what", choices=["model", "space", "dataset"])
    parser.add_argument("--public", action="store_true")
    parser.add_argument("--solution", type=Path)
    args = parser.parse_args()
    token = get_token()
    api = HfApi(token=token)
    private = not args.public
    if args.what == "model":
        upload_model(api, private)
    elif args.what == "space":
        upload_space(api, private, token)
    else:
        if not args.solution:
            sys.exit("--solution is required for the dataset (the test labels come from it).")
        upload_dataset(api, private, args.solution)


if __name__ == "__main__":
    main()
