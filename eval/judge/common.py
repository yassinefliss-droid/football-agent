"""Shared helpers for the LLM-as-a-Judge study."""
import json
from pathlib import Path

JUDGE_DIR = Path(__file__).resolve().parent
DATA_DIR = JUDGE_DIR / "data"
EVAL_DIR = JUDGE_DIR.parent

ANSWERS = DATA_DIR / "answers.jsonl"        # agent answers + retrieved contexts (generate.py)
ANNOTATIONS = DATA_DIR / "annotations.csv"  # human scores 1-5, filled by hand (annotate.py)
METRICS = ["faithfulness", "relevance"]     # what every tool/judge scores

# Judges run locally with Ollama. Short names are used in file names and tables.
JUDGES = {"qwen": "qwen2.5:7b", "gemma": "gemma2:9b"}


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n")


def load_questions() -> list[dict]:
    """The 26 main questions + the 12 extra ones."""
    return read_jsonl(EVAL_DIR / "questions.jsonl") + read_jsonl(EVAL_DIR / "questions_extra.jsonl")


def scores_path(tool: str, judge: str) -> Path:
    return DATA_DIR / f"scores_{tool}_{judge}.jsonl"


def resume(tool: str, judge: str) -> tuple[dict[str, dict], list[dict]]:
    """Scores already saved for (tool, judge) and the answers still to score (missing or with a failed metric).

    A judge crash (e.g. Ollama stopped) then only costs the unfinished rows, not the whole run."""
    path = scores_path(tool, judge)
    done = {r["id"]: r for r in read_jsonl(path)} if path.exists() else {}
    todo = [a for a in read_jsonl(ANSWERS) if any(done.get(a["id"], {}).get(m) is None for m in METRICS)]
    return done, todo


def save_merged(tool: str, judge: str, done: dict[str, dict], new_rows: list[dict]) -> None:
    """Merge new scores into the saved ones (new non-null values win) and write in the answers' order."""
    for row in new_rows:
        old = done.get(row["id"], {})
        done[row["id"]] = {"id": row["id"], **{m: row.get(m) if row.get(m) is not None else old.get(m) for m in METRICS}}
    ordered = [done[a["id"]] for a in read_jsonl(ANSWERS) if a["id"] in done]
    write_jsonl(scores_path(tool, judge), ordered)
