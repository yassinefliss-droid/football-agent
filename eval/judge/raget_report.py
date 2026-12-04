"""RAGET step 3 (venv Giskard 2): correctness vs the reference answers, by question type and RAG component.

    .venv-giskard2/bin/python -m eval.judge.raget_report
Answers "on which question types and in which component does my RAG fail?". HTML report in data/raget_report.html.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from eval.judge.raget_setup import AGENT_ANSWERS, AGENT_DESCRIPTION, REPORT_HTML, TESTSET, configure, load_knowledge_base  # noqa: E402


def main() -> None:
    import argparse

    from giskard.rag import AgentAnswer, QATestset, evaluate

    parser = argparse.ArgumentParser()
    parser.add_argument("--judge-model", default="groq/openai/gpt-oss-20b",
                        help="litellm model id; Groq quotas are per model, so another model has a fresh budget")
    configure(parser.parse_args().judge_model)
    testset = QATestset.load(str(TESTSET))
    answers = {r["id"]: r for r in map(json.loads, AGENT_ANSWERS.read_text().splitlines()) if r}
    # API errors are not answers of the agent: scoring them 0 would blame the RAG for a rate limit, so skip them
    kept = [s for s in testset.samples if not answers[s.id]["answer"].startswith("AGENT ERROR")]
    print(f"{len(kept)}/{len(testset.samples)} questions evaluated ({len(testset.samples) - len(kept)} skipped: API errors)")
    testset = QATestset(kept)
    in_order = [AgentAnswer(message=answers[s.id]["answer"], documents=answers[s.id]["contexts"]) for s in kept]
    report = evaluate(in_order, testset=testset, knowledge_base=load_knowledge_base(),
                      agent_description=AGENT_DESCRIPTION)
    report.save(str(REPORT_HTML.with_suffix("")))
    report.to_html(str(REPORT_HTML))
    print("Correctness by question type:\n", report.correctness_by_question_type())
    print("\nComponent scores:\n", report.component_scores())
    print(f"\nHTML report: {REPORT_HTML}")


if __name__ == "__main__":
    main()
