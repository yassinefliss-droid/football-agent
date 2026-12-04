"""RAGET step 1 (venv Giskard 2): Giskard generates test questions from the corpus, with a reference answer.

    .venv-giskard2/bin/python -m eval.judge.raget_testset --per-type 4
Question types (each one stresses a different component of the RAG): simple, complex, distracting element,
situational, double, out of scope. `--per-type` questions are generated for each type.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from eval.judge.raget_setup import AGENT_DESCRIPTION, TESTSET, configure, load_knowledge_base  # noqa: E402


def main() -> None:
    from giskard.rag import generate_testset
    from giskard.rag.question_generators import (complex_questions, distracting_questions, double_questions,
                                                 oos_questions, simple_questions, situational_questions)

    parser = argparse.ArgumentParser()
    parser.add_argument("--per-type", type=int, default=4)
    parser.add_argument("--judge-model", default="groq/openai/gpt-oss-120b")
    args = parser.parse_args()
    configure(args.judge_model)
    generators = [simple_questions, complex_questions, distracting_questions,
                  situational_questions, double_questions, oos_questions]
    for g in generators:  # less neighbouring context per question: requests must fit Groq's 8000 tokens/minute
        g._context_neighbors = 1
    testset = generate_testset(
        # Giskard splits num_questions between the generators (it is a total, despite its docstring)
        load_knowledge_base(), num_questions=args.per_type * len(generators),
        question_generators=generators,
        agent_description=AGENT_DESCRIPTION,
    )
    testset.save(str(TESTSET))
    print(f"{len(testset)} questions -> {TESTSET}")
    print(testset.to_pandas()[["question", "metadata"]].to_string(max_colwidth=80))


if __name__ == "__main__":
    main()
