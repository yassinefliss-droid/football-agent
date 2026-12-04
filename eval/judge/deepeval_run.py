"""DeepEval metrics (Faithfulness, AnswerRelevancy) with a local Ollama judge.

    python -m eval.judge.deepeval_run --judge qwen
Scores are in [0, 1].
"""
import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
os.environ.setdefault("DEEPEVAL_TELEMETRY_OPT_OUT", "YES")

from app.config import settings  # noqa: E402
from eval.judge.common import JUDGES, resume, save_merged  # noqa: E402


def make_model(ollama_model: str):
    """Wrap a LangChain ChatOllama as a DeepEval judge (structured JSON output when a schema is asked)."""
    from deepeval.models import DeepEvalBaseLLM
    from langchain_ollama import ChatOllama

    class OllamaJudge(DeepEvalBaseLLM):
        def __init__(self):
            self.chat = ChatOllama(model=ollama_model, base_url=settings.ollama_base_url, temperature=0)

        def load_model(self):
            return self.chat

        def generate(self, prompt: str, schema=None):
            if schema is None:
                return self.chat.invoke(prompt).content
            return self.chat.with_structured_output(schema).invoke(prompt)

        async def a_generate(self, prompt: str, schema=None):
            return self.generate(prompt, schema)

        def get_model_name(self):
            return ollama_model

    return OllamaJudge()


def main() -> None:
    from deepeval.metrics import AnswerRelevancyMetric, FaithfulnessMetric
    from deepeval.test_case import LLMTestCase

    parser = argparse.ArgumentParser()
    parser.add_argument("--judge", choices=JUDGES, required=True)
    args = parser.parse_args()
    model = make_model(JUDGES[args.judge])

    done, todo = resume("deepeval", args.judge)
    rows = []
    for r in todo:
        case = LLMTestCase(input=r["question"], actual_output=r["answer"], retrieval_context=r["contexts"] or ["(empty)"])
        out = {"id": r["id"]}
        for metric, cls in [("faithfulness", FaithfulnessMetric), ("relevance", AnswerRelevancyMetric)]:
            try:
                m = cls(model=model, async_mode=False, verbose_mode=False)
                m.measure(case)
                out[metric] = m.score
            except Exception as exc:  # a judge that cannot produce valid JSON counts as missing, not as 0
                print(f"{r['id']} {metric}: {exc}")
                out[metric] = None
        rows.append(out)
        print(out, flush=True)
        save_merged("deepeval", args.judge, done, rows[-1:])  # save after each row


if __name__ == "__main__":
    main()
