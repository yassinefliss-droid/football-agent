"""Central configuration, read from environment variables (and a local .env file).

Keeping every setting here means the same code runs locally (Ollama) and in the
cloud (Groq API) by changing only environment variables, never the code.
"""
import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")


@dataclass(frozen=True)
class Settings:
    # LLM
    llm_provider: str = os.getenv("LLM_PROVIDER", "ollama")  # "ollama" or "groq"
    ollama_model: str = os.getenv("OLLAMA_MODEL", "qwen2.5:7b")
    ollama_base_url: str = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    groq_model: str = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")

    # Azure OpenAI (v1 endpoint, API key); the deployment name is used as the model name
    azure_api_key: str = os.getenv("AZURE_OPENAI_API_KEY", "")
    azure_base_url: str = os.getenv("AZURE_OPENAI_BASE_URL", "")
    azure_deployment: str = os.getenv("AZURE_OPENAI_DEPLOYMENT", "gpt-4.1-mini")

    # Tracing (Langfuse, optional): traces are sent only if both keys are set.
    # LANGFUSE_BASE_URL (default https://cloud.langfuse.com) is read by the Langfuse SDK itself.
    langfuse_public_key: str = os.getenv("LANGFUSE_PUBLIC_KEY", "")
    langfuse_secret_key: str = os.getenv("LANGFUSE_SECRET_KEY", "")

    # Data
    db_path: Path = Path(os.getenv("DB_PATH", ROOT / "data" / "football.db"))
    docs_dir: Path = Path(os.getenv("DOCS_DIR", ROOT / "data" / "docs"))
    qdrant_path: Path = Path(os.getenv("QDRANT_PATH", ROOT / "data" / "qdrant"))
    collection: str = os.getenv("QDRANT_COLLECTION", "football_knowledge")

    # Retrieval
    dense_model: str = os.getenv("DENSE_MODEL", "BAAI/bge-small-en-v1.5")
    sparse_model: str = os.getenv("SPARSE_MODEL", "Qdrant/bm25")
    top_k: int = int(os.getenv("TOP_K", "5"))


settings = Settings()
