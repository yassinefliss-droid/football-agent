"""Giskard 2.x RAGET (RAG Evaluation Toolkit): shared setup. Runs in .venv-giskard2, NOT in .venv.

Giskard 2 and Giskard 3 cannot share an environment, so RAGET lives in its own venv:
    python3 -m venv .venv-giskard2
    .venv-giskard2/bin/pip install "giskard[llm]==2.19.1" "pyarrow<18" "datasets<3"
Models, through litellm: generator and judge = openai/gpt-oss-120b on Groq (needs GROQ_API_KEY, read from .env);
embeddings = nomic-embed-text on local Ollama. A 7B local model (qwen2.5:7b) does not follow Giskard's JSON format.
"""
import os
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DOCS_DIR = Path(os.getenv("DOCS_DIR", ROOT / "data" / "docs"))
DATA_DIR = Path(__file__).resolve().parent / "data"
SET = f"_{os.environ['RAGET_SET']}" if os.environ.get("RAGET_SET") else ""  # e.g. RAGET_SET=large: a bigger test set
TESTSET = DATA_DIR / f"raget_testset{SET}.jsonl"
TAG = f"_{os.environ['RAGET_TAG']}" if os.environ.get("RAGET_TAG") else ""  # one set of results per agent model
AGENT_ANSWERS = DATA_DIR / f"raget_answers{TAG}.jsonl"
REPORT_HTML = DATA_DIR / f"raget_report{TAG}.html"

AGENT_DESCRIPTION = ("A football analyst chatbot about international football. It answers with exact statistics "
                     "from a match database and with history, rules and context from Wikipedia articles "
                     "(World Cups, Euros, Africa Cup of Nations, famous matches, VAR, national teams).")


def load_env_key(name: str) -> None:
    """Read one variable from the project's .env (this venv has no python-dotenv)."""
    env = ROOT / ".env"
    if name in os.environ or not env.exists():
        return
    for line in env.read_text().splitlines():
        if line.startswith(f"{name}="):
            os.environ[name] = line.split("=", 1)[1].strip().strip('"').strip("'")


def configure(judge_model: str = "groq/openai/gpt-oss-120b") -> None:
    os.environ.setdefault("OLLAMA_API_BASE", "http://localhost:11434")  # for the embeddings
    load_env_key("GROQ_API_KEY")
    if judge_model == "azure":  # Azure OpenAI v1 endpoint = OpenAI-compatible: litellm "openai/<deployment>"
        for name in ("AZURE_OPENAI_API_KEY", "AZURE_OPENAI_BASE_URL", "AZURE_OPENAI_DEPLOYMENT"):
            load_env_key(name)
        os.environ["OPENAI_API_KEY"] = os.environ["AZURE_OPENAI_API_KEY"]
        os.environ["OPENAI_API_BASE"] = os.environ["AZURE_OPENAI_BASE_URL"]
        judge_model = f"openai/{os.environ.get('AZURE_OPENAI_DEPLOYMENT', 'gpt-4.1-mini')}"
    import giskard
    from giskard.llm.client.litellm import LiteLLMClient

    class PatientClient(LiteLLMClient):
        """Groq's free tier allows ~8000 tokens/minute and one Giskard request is ~5500 tokens: on a rate limit,
        wait for the window to reset and retry instead of letting Giskard drop the question."""

        def complete(self, *args, **kwargs):
            import re
            import time

            import litellm

            kwargs.setdefault("max_tokens", 3000)  # the limit counts the tokens the model MAY generate
            for attempt in range(300):
                try:
                    return super().complete(*args, **kwargs)
                except litellm.RateLimitError as exc:
                    if "too large" in str(exc):  # one request above the whole per-minute budget: waiting is useless
                        raise
                    # Groq says how long to wait ("Please try again in 35.8s" / "90ms" / "2m3s")
                    match = re.search(r"try again in (?:(\d+)m)?([\d.]+)(ms|s)", str(exc))
                    wait = 20.0
                    if match:
                        wait = float(match.group(2)) / (1000 if match.group(3) == "ms" else 1) + 60 * int(match.group(1) or 0)
                    wait = min(max(wait, 1.0) + 1.0, 600.0)
                    print(f"[rate limit] waiting {wait:.0f} s (attempt {attempt + 1})", flush=True)
                    time.sleep(wait)
            return super().complete(*args, **kwargs)

    giskard.llm.set_default_client(PatientClient(judge_model, disable_structured_output=True))
    giskard.llm.set_embedding_model("ollama/nomic-embed-text")


def chunk_article(text: str, max_chars: int = 1800) -> list[str]:
    """Split an article on paragraph boundaries into passages of at most ~max_chars (Giskard would otherwise
    send whole articles of up to 70 000 characters to the LLM)."""
    chunks, current = [], ""
    for paragraph in text.split("\n\n"):
        paragraph = paragraph.strip()
        if not paragraph:
            continue
        while len(paragraph) > max_chars:  # a very long paragraph: cut it
            if current:
                chunks.append(current)
                current = ""
            chunks.append(paragraph[:max_chars])
            paragraph = paragraph[max_chars:]
        if len(current) + len(paragraph) + 2 > max_chars and current:
            chunks.append(current)
            current = ""
        current = f"{current}\n\n{paragraph}" if current else paragraph
    if current:
        chunks.append(current)
    return chunks


def load_knowledge_base():
    """One row per passage of the Wikipedia corpus (the same texts the agent's Qdrant index was built from)."""
    from giskard.rag import KnowledgeBase

    rows = [{"title": p.stem.replace("_", " "), "text": f"{p.stem.replace('_', ' ')}: {chunk}"}
            for p in sorted(DOCS_DIR.glob("*.md")) for chunk in chunk_article(p.read_text())]
    return KnowledgeBase(pd.DataFrame(rows), columns=["text"], seed=0)
