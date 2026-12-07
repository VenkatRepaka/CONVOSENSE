"""Zero-shot LLM baseline with Claude, run through code on every item.

The Phase 2a LLM baseline (GPT-5 in the ChatGPT web page) covered only 50
of the 101 test conversations and was pasted in by hand. This script runs the
same team prompt (``baselines/llm/prompt.txt``) through the Anthropic API on
the full validation and test sets, one conversation per call, so the LLM can
be compared with the other candidates on equal terms.

Responses are cached in ``baselines/llm_claude/cache/``, so a rerun makes no
new API calls and gives the same predictions.

The API key is read from the ANTHROPIC_API_KEY environment variable (on
Windows, also from the user's saved environment variables). It is never
written to disk.

Run from the repository root::

    python src/phase3/llm_baseline_claude.py
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "app"))
from convosense_tone import LABELS  # noqa: E402

MODEL = os.environ.get("CLAUDE_MODEL", "claude-opus-5-5")
EFFORT = "medium"
PROMPT_FILE = REPO_ROOT / "baselines" / "llm" / "prompt.txt"
OUT_DIR = REPO_ROOT / "baselines" / "llm_claude"
CACHE_DIR = OUT_DIR / "cache"

SCHEMA = {
    "type": "object",
    "properties": {"label": {"type": "string", "enum": LABELS}},
    "required": ["label"],
    "additionalProperties": False,
}


def ensure_api_key() -> None:
    if os.environ.get("ANTHROPIC_API_KEY"):
        return
    if sys.platform == "win32":
        import winreg
        try:
            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment") as key:
                os.environ["ANTHROPIC_API_KEY"] = winreg.QueryValueEx(key, "ANTHROPIC_API_KEY")[0]
                return
        except OSError:
            pass
    sys.exit("ANTHROPIC_API_KEY is not set.")


def system_prompt() -> str:
    """The team's Phase 2a prompt, without its batch reply format (each call here labels one item)."""
    text = PROMPT_FILE.read_text(encoding="utf-8")
    text = text.split("Reply with one JSON object per item")[0].rstrip()
    return text + "\n\nReply with the label only, in the JSON format requested."


def user_message(row) -> str:
    return (
        f"<conversation>\n{row['conversation']}\n</conversation>\n\n"
        f"<last_customer_message>\n{row['last_customer_message']}\n</last_customer_message>"
    )


def label_one(system: str, row) -> dict:
    user = user_message(row)
    key = hashlib.sha256(f"{MODEL}|{EFFORT}|{system}|{user}".encode()).hexdigest()[:24]
    path = CACHE_DIR / f"{key}.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    ensure_api_key()  # only needed when a response is not in the cache
    import anthropic

    client = anthropic.Anthropic()
    started = time.perf_counter()
    response = client.messages.create(
        model=MODEL,
        max_tokens=2000,
        system=system,
        output_config={"effort": EFFORT, "format": {"type": "json_schema", "schema": SCHEMA}},
        messages=[{"role": "user", "content": user}],
    )
    if response.stop_reason == "refusal":
        raise RuntimeError(f"Claude refused item {row['id']}")
    out = json.loads(next(block.text for block in response.content if block.type == "text"))
    out["seconds"] = round(time.perf_counter() - started, 2)
    out["usage"] = {"input": response.usage.input_tokens, "output": response.usage.output_tokens}
    path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


def main() -> None:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    system = system_prompt()
    for split in ["validation", "test"]:
        df = pd.read_csv(REPO_ROOT / "competition" / "participant" / f"{split}.csv", dtype=str, keep_default_na=False)
        with ThreadPoolExecutor(max_workers=8) as pool:
            results = list(pool.map(lambda r: label_one(system, r), [row for _, row in df.iterrows()]))
        pred = pd.DataFrame({
            "id": df["id"],
            "label": [LABELS.index(r["label"]) + 1 for r in results],
            "seconds": [r.get("seconds") for r in results],
            "input_tokens": [r["usage"]["input"] for r in results],
            "output_tokens": [r["usage"]["output"] for r in results],
        })
        pred.to_csv(OUT_DIR / f"predictions_{split}.csv", index=False)
        print(f"{split}: {len(pred)} predictions -> {OUT_DIR / f'predictions_{split}.csv'}")
    (OUT_DIR / "run.json").write_text(json.dumps({
        "model": MODEL, "effort": EFFORT, "prompt": "baselines/llm/prompt.txt (batch reply format removed)",
        "shots": 0, "structured_output": "JSON schema with the five tone names",
        "items": "every validation and test conversation, one API call each",
    }, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
