"""Giskard checks (Groundedness, AnswerRelevance) with a local Ollama judge.

    python -m eval.judge.giskard_run --judge qwen
Giskard 3 checks are pass/fail: scores are 1 (pass) or 0 (fail).
"""
import argparse
import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from app.config import settings  # noqa: E402
from eval.judge.common import JUDGES, resume, save_merged  # noqa: E402


async def run(judge_name: str) -> list[dict]:
    from giskard.agents import Generator
    from giskard.checks import AnswerRelevance, Groundedness, Interaction, LLMChatJudge, Trace
    from giskard.llm import configure

    # Giskard 3 has no Ollama provider: use the OpenAI-compatible endpoint of Ollama under the alias "ollama".
    configure("ollama", provider="openai", base_url=f"{settings.ollama_base_url}/v1", api_key="ollama")
    generator = Generator(model=f"ollama/{JUDGES[judge_name]}")
    judge = LLMChatJudge(generator=generator)
    done, todo = resume("giskard", judge_name)
    rows = []
    for r in todo:
        trace = Trace(interactions=[Interaction(inputs=r["question"], outputs=r["answer"],
                                                metadata={"context": r["contexts"] or ["(empty)"]})])
        out = {"id": r["id"]}
        for metric, check in [("faithfulness", Groundedness(judge=judge)), ("relevance", AnswerRelevance(judge=judge))]:
            try:
                result = await check.run(trace)
                out[metric] = int(result.passed)
            except Exception as exc:
                print(f"{r['id']} {metric}: {exc}")
                out[metric] = None
        rows.append(out)
        print(out, flush=True)
        save_merged("giskard", judge_name, done, rows[-1:])  # save after each row
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--judge", choices=JUDGES, required=True)
    args = parser.parse_args()
    asyncio.run(run(args.judge))


if __name__ == "__main__":
    main()
