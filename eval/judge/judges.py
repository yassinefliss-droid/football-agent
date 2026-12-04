"""Our own minimal LLM judge (no library), a baseline next to DeepEval and Giskard.

A local Ollama model (qwen / gemma) scores each answer from 1 to 5 on:
  faithfulness : is the answer supported by the retrieved contexts only?
  relevance    : does the answer address the question?

    python -m eval.judge.judges --judge qwen
"""
import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from app.config import settings  # noqa: E402
from eval.judge.common import JUDGES, resume, save_merged  # noqa: E402

PROMPTS = {
    "faithfulness": """You are a strict evaluator. Check whether the ANSWER is supported by the CONTEXT only.
Score 1-5: 5 = every claim is supported by the context; 3 = some claims are not in the context;
1 = mostly invented or contradicts the context. If the context is empty, any factual claim is unsupported.

CONTEXT:
{context}

ANSWER:
{answer}

Reply with JSON only: {{"score": <1-5>, "reason": "<one sentence>"}}""",
    "relevance": """You are a strict evaluator. Check whether the ANSWER addresses the QUESTION.
Score 1-5: 5 = fully and directly answers; 3 = partial or vague; 1 = does not answer or off-topic.
Do not judge whether the facts are true, only whether the answer responds to the question.

QUESTION:
{question}

ANSWER:
{answer}

Reply with JSON only: {{"score": <1-5>, "reason": "<one sentence>"}}""",
}


def parse_score(text: str) -> int | None:
    """Extract the 1-5 score from the judge reply (JSON, or a bare number as a fallback)."""
    try:
        value = json.loads(text)["score"]
    except (ValueError, KeyError, TypeError):
        match = re.search(r'"?score"?\s*[:=]?\s*([1-5])\b', text) or re.search(r"\b([1-5])\b", text)
        value = match.group(1) if match else None
    try:
        score = int(value)
    except (TypeError, ValueError):
        return None
    return score if 1 <= score <= 5 else None


def judge_row(llm, row: dict) -> dict:
    context = "\n\n".join(row["contexts"])[:6000] or "(empty)"
    out = {"id": row["id"]}
    for metric, template in PROMPTS.items():
        prompt = template.format(context=context, answer=row["answer"], question=row["question"])
        out[metric] = parse_score(llm.invoke(prompt).content)
    return out


def main() -> None:
    from langchain_ollama import ChatOllama

    parser = argparse.ArgumentParser()
    parser.add_argument("--judge", choices=JUDGES, required=True)
    args = parser.parse_args()
    llm = ChatOllama(model=JUDGES[args.judge], base_url=settings.ollama_base_url, temperature=0, format="json")
    done, todo = resume("custom", args.judge)
    rows = []
    try:
        for r in todo:
            rows.append(judge_row(llm, r))
            print(rows[-1], flush=True)
    finally:  # keep what was scored even if the judge crashes midway
        save_merged("custom", args.judge, done, rows)


if __name__ == "__main__":
    main()
