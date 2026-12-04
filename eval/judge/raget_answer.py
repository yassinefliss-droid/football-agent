"""RAGET step 2 (main venv): the agent answers the generated questions.

    .venv/bin/python -m eval.judge.raget_answer
Writes one line per question, in testset order: the answer and the retrieved contexts.
"""
import json
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from app.agent import ask, flush_traces  # noqa: E402
from eval.judge.common import read_jsonl, write_jsonl  # noqa: E402
from eval.judge.raget_setup import AGENT_ANSWERS, TESTSET  # noqa: E402


def ask_patiently(question: str, tries: int = 12) -> dict:
    """Groq rate limits ("try again in 4m50s") are waited out; an error is returned as AGENT ERROR otherwise."""
    for attempt in range(tries):
        try:
            return ask(question)
        except Exception as exc:
            text = str(exc)
            match = re.search(r"try again in (?:(\d+)m)?([\d.]+)(ms|s)", text)
            if "429" in text and match:  # per-minute / per-day window: wait for it to reopen
                wait = float(match.group(2)) / (1000 if match.group(3) == "ms" else 1) + 60 * int(match.group(1) or 0)
                print(f"[rate limit] waiting {wait + 2:.0f} s (attempt {attempt + 1}/{tries})", flush=True)
                time.sleep(min(wait + 2, 1800))
                continue
            return {"answer": f"AGENT ERROR: {text}", "tool_calls": []}
    return {"answer": "AGENT ERROR: rate limit not lifted", "tool_calls": []}


def main() -> None:
    """Resumable: answers already saved without error are kept, only the missing / failed ones are asked again."""
    done = {r["id"]: r for r in read_jsonl(AGENT_ANSWERS)} if AGENT_ANSWERS.exists() else {}
    rows = []
    for q in read_jsonl(TESTSET):
        old = done.get(q["id"])
        if old and not old["answer"].startswith("AGENT ERROR"):
            rows.append(old)
            continue
        result = ask_patiently(q["question"])
        rows.append({"id": q["id"], "answer": result["answer"],
                     "contexts": [c["output"] for c in result["tool_calls"]],
                     "tools": [c["tool"] for c in result["tool_calls"]]})
        print(json.dumps({"q": q["question"][:70], "tools": rows[-1]["tools"],
                          "error": rows[-1]["answer"].startswith("AGENT ERROR")}), flush=True)
        write_jsonl(AGENT_ANSWERS, rows + [done[r["id"]] for r in read_jsonl(TESTSET)[len(rows):] if r["id"] in done])
    flush_traces()
    write_jsonl(AGENT_ANSWERS, rows)
    errors = sum(r["answer"].startswith("AGENT ERROR") for r in rows)
    print(f"{len(rows)} answers ({errors} errors) -> {AGENT_ANSWERS}")


if __name__ == "__main__":
    main()
