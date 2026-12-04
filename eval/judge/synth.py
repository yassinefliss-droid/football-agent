"""Synthetic questions: an LLM writes new test questions from the Wikipedia corpus.

    python -m eval.judge.synth --n 20 [--judge qwen]
Writes eval/judge/data/synthetic_questions.jsonl in the same format as questions.jsonl
(type "rag", keywords = answer key terms, source = article). Review them by hand before
using them as a test set: a generated question can be ambiguous or wrong.
"""
import argparse
import json
import random
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from app.config import settings  # noqa: E402
from eval.judge.common import DATA_DIR, JUDGES, write_jsonl  # noqa: E402

PROMPT = """Here is an extract of a Wikipedia article titled "{title}".

{passage}

Write ONE factual question in English that this extract answers precisely (a name, a year, a place or a number).
Reply with JSON only: {{"question": "...", "answer": "...", "keywords": ["1-3 key words of the answer"]}}"""


def passages(docs_dir: Path, rng: random.Random, n: int) -> list[tuple[str, str]]:
    files = sorted(docs_dir.glob("*.md"))
    out = []
    for path in rng.sample(files, min(n, len(files))):
        text = path.read_text()
        paragraphs = [p for p in re.split(r"\n\s*\n", text) if 300 < len(p) < 1500]
        if paragraphs:
            out.append((path.stem.replace("_", " "), rng.choice(paragraphs)))
    return out


def main() -> None:
    from langchain_ollama import ChatOllama

    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=20)
    parser.add_argument("--judge", choices=JUDGES, default="qwen")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    llm = ChatOllama(model=JUDGES[args.judge], base_url=settings.ollama_base_url, temperature=0.3, format="json")

    rows = []
    for i, (title, passage) in enumerate(passages(settings.docs_dir, random.Random(args.seed), args.n), 1):
        try:
            data = json.loads(llm.invoke(PROMPT.format(title=title, passage=passage)).content)
            rows.append({"id": f"synth_{i:02d}", "type": "rag", "question": data["question"],
                         "keywords": [[k] for k in data["keywords"]], "reference_answer": data["answer"],
                         "expected_tools": ["search_football_knowledge"], "expected_titles": [title], "synthetic": True})
        except (ValueError, KeyError, TypeError) as exc:
            print(f"skip {title}: {exc}")
    write_jsonl(DATA_DIR / "synthetic_questions.jsonl", rows)
    print(f"{len(rows)} questions -> {DATA_DIR / 'synthetic_questions.jsonl'}")


if __name__ == "__main__":
    main()
