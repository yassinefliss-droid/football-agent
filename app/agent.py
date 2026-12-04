"""The football analyst agent: an LLM that decides which tool to call.

Agent loop (ReAct pattern, implemented by LangChain's create_agent / LangGraph):
  question -> LLM thinks -> calls a tool -> reads the result -> calls another tool or answers.
Two tools:
  - query_database:           exact statistics via SQL (scores, counts, top scorers...)
  - search_football_knowledge: history and context via RAG over Wikipedia articles
"""
import time
from functools import lru_cache

from langchain.agents import create_agent
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.tools import tool
from langgraph.errors import GraphRecursionError

from app.config import settings
from app.llm import get_llm
from app.sql_tool import get_schema, run_query


@lru_cache
def get_knowledge_base():
    """Loaded once (embedding models take a few seconds to load)."""
    from qdrant_client import QdrantClient

    from app.rag import FastEmbedDense, FastEmbedSparse, KnowledgeBase

    return KnowledgeBase(
        QdrantClient(path=str(settings.qdrant_path)), settings.collection,
        FastEmbedDense(settings.dense_model), FastEmbedSparse(settings.sparse_model),
    )


@tool
def query_database(sql: str) -> str:
    """Run ONE read-only SQLite SELECT query on the international football database
    (matches since 1872, goals, penalty shootouts) and return the rows.
    Use it for any number: results, scores, counts, rankings, top scorers, head-to-head records."""
    return run_query(sql, settings.db_path)


@tool
def search_football_knowledge(query: str) -> str:
    """Search Wikipedia articles about football history (World Cups, Euros, Africa Cup of Nations,
    famous matches, rules, VAR, national teams). Use it for context, stories, explanations and
    anything that is not a statistic. Returns numbered passages with their source."""
    from app.rag import format_results

    return format_results(get_knowledge_base().search(query, k=settings.top_k))


SYSTEM_PROMPT = """You are a football analyst assistant for international (national team) football.

Tools:
- query_database: for statistics and facts that can be counted. Write SQLite SQL for the schema below.
- search_football_knowledge: for history, context, explanations and rules.
You may call both tools for one question (e.g. a statistic plus its context).

Rules:
- Never invent a number: every statistic must come from query_database.
- If a query returns an ERROR or no rows, read the message, fix the query and retry (at most 3 times).
- Team names are in English as in the data (e.g. 'Tunisia', 'United States', 'Ivory Coast').
  A team plays either at home or away: filter with (home_team = X OR away_team = X).
- Tournament names: 'FIFA World Cup', 'African Cup of Nations', 'UEFA Euro', 'Copa América', 'Friendly'...
  Use LIKE '%World Cup%' carefully: it also matches 'FIFA World Cup qualification'.
- The year of a match is substr(date, 1, 4).
- When you use search_football_knowledge, cite the sources as [title].
- Use only what the tools returned. If the tools do not give an answer (no rows, passages without the fact),
  say so plainly ("I could not find this in the database or the articles"). Never fill the gap from memory:
  no prize money, dates, scorers or counts that no tool returned. Empty or missing data is not a zero.
- If a question has several parts, answer each part from the tools and state which part you could not find.
- Stop as soon as you have what you need: do not repeat a query that already worked.
- Answer concisely, in the language of the question.

Database schema:
{schema}
"""


def get_callbacks() -> list:
    """Langfuse tracing (optional): every question becomes a trace with the LLM calls, tool calls,
    inputs/outputs, latency and token usage. Enabled only when the Langfuse keys are set."""
    if not (settings.langfuse_public_key and settings.langfuse_secret_key):
        return []
    try:
        from langfuse.langchain import CallbackHandler
    except ImportError:
        return []
    return [CallbackHandler()]


def flush_traces() -> None:
    """Send pending traces now (matters for short-lived processes such as the evaluation script)."""
    if get_callbacks():
        from langfuse import get_client

        get_client().flush()


@lru_cache
def get_agent():
    prompt = SYSTEM_PROMPT.format(schema=get_schema(settings.db_path))
    return create_agent(get_llm(), tools=[query_database, search_football_knowledge], system_prompt=prompt)


def ask(question: str) -> dict:
    """Run the agent and return the answer plus a trace of the tool calls (for the UI and the evaluation)."""
    start = time.perf_counter()
    try:
        result = get_agent().invoke(
            {"messages": [{"role": "user", "content": question}]},
            config={
                "recursion_limit": 15,  # hard stop: an agent must never loop forever
                "callbacks": get_callbacks(),
                "run_name": "football-agent",
                "metadata": {"llm_provider": settings.llm_provider},
            },
        )
    except GraphRecursionError:  # found by the RAGET evaluation: answer cleanly instead of crashing
        return {"answer": "I could not find a reliable answer to this question with my tools "
                          "(the search did not converge). Try rephrasing it or splitting it into simpler questions.",
                "tool_calls": [], "latency_s": round(time.perf_counter() - start, 2)}
    messages = result["messages"]

    tool_calls = []
    outputs = {m.tool_call_id: m.content for m in messages if isinstance(m, ToolMessage)}
    for m in messages:
        if isinstance(m, AIMessage):
            for call in m.tool_calls:
                tool_calls.append({"tool": call["name"], "args": call["args"], "output": outputs.get(call["id"], "")})

    return {
        "answer": messages[-1].content,
        "tool_calls": tool_calls,
        "latency_s": round(time.perf_counter() - start, 2),
    }
