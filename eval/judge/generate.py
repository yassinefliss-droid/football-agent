"""Step 1: run the agent on every question and save answer + retrieved contexts.

Contexts are what the agent actually saw (SQL rows, Wikipedia passages): a faithful answer
must be supported by them. `auto_correct` is the deterministic check of eval/checks.py
(gold SQL / keywords), used as a second reference next to the human scores.

    python -m eval.judge.generate [--limit N]
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from app.agent import ask, flush_traces  # noqa: E402
from app.config import settings  # noqa: E402
from eval.checks import check_keywords, check_sql, gold_values  # noqa: E402
from eval.judge.common import ANSWERS, load_questions, write_jsonl  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()

    rows = []
    for q in load_questions()[: args.limit]:
        try:
            result = ask(q["question"])
        except Exception as exc:  # keep going: one failure must not lose the whole run
            result = {"answer": f"AGENT ERROR: {exc}", "tool_calls": [], "latency_s": 0.0}
        correct = True
        if "gold_sql" in q:
            correct &= check_sql(result["answer"], gold_values(q["gold_sql"], settings.db_path))
        if "keywords" in q:
            correct &= check_keywords(result["answer"], q["keywords"])
        rows.append({
            "id": q["id"], "type": q["type"], "question": q["question"],
            "answer": result["answer"],
            "contexts": [c["output"] for c in result["tool_calls"]],
            "tools": [c["tool"] for c in result["tool_calls"]],
            "auto_correct": int(correct),
        })
        print(f"{'OK' if correct else 'KO'} {q['id']}  {q['question'][:70]}")
    flush_traces()
    write_jsonl(ANSWERS, rows)
    print(f"\n{len(rows)} answers -> {ANSWERS}")


if __name__ == "__main__":
    main()
