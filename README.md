# ⚽ Football Analyst Agent

An **LLM agent** that answers questions about 150 years of international football by
**writing SQL** on a statistics database and **searching Wikipedia with hybrid RAG**,
then citing its sources. Evaluated on a labelled question set, unit-tested and containerised.

> "Who was the first African team to reach a World Cup semi-final, and what was their record in that tournament?"
> → the agent searches Wikipedia (Morocco, 2022) **and** queries the database for Morocco's 2022 results.

## Architecture

```mermaid
flowchart LR
    U[User] --> UI[Streamlit UI] & API[FastAPI /ask]
    UI --> A
    API --> A[LangChain agent<br/>ReAct loop]
    A <--> LLM[LLM<br/>Ollama local / Groq cloud]
    A -->|query_database| SQL[(SQLite<br/>49.5k matches<br/>48k goals)]
    A -->|search_football_knowledge| R[Hybrid retriever]
    R --> Q[(Qdrant<br/>dense bge-small + BM25<br/>RRF fusion)]
    Q --- W[~40 Wikipedia articles]
```

## Results

Measured with `python eval/run_eval.py` on 26 hand-written questions (15 SQL, 9 RAG, 2 mixed).
Gold answers for SQL questions are computed live from the database, so the test set stays
valid when the dataset is updated. Full report: [`eval/results.md`](eval/results.md).

| Metric | Ollama `qwen2.5:7b` (local) | Azure `gpt-4.1-mini` (2 runs) |
|---|---|---|
| Retrieval hit rate@5 (9 RAG questions) — dense / BM25 / **hybrid** | 89% / 100% / 100% | same (no LLM involved) |
| Answer accuracy — SQL questions | 53% (8/15) | 100% (15/15) in both runs |
| Answer accuracy — RAG questions | 89% (8/9) | 100% (9/9) / 89% (8/9) |
| Answer accuracy — all questions | 62% (16/26) | 100% (26/26) / 96% (25/26) |
| Correct tool routing | 96% (25/26)* | 96% (25/26) / 92% (24/26) |
| Median latency | 42 s (local laptop) | 2.4 s / 2.8 s |

The Azure column was measured twice with the same code: the agent is not deterministic, so the two runs differ by one
question. The Qwen report is kept in [`eval/results_qwen2.5-7b_local.md`](eval/results_qwen2.5-7b_local.md).

\* Routing counts a question as correct when the expected tool was called. For Qwen, the two mixed
questions only called SQL: the host country came from the model's memory, not from a source.

**Error analysis (Qwen 7B).** Most SQL failures come from tournament filtering: the model matches
`LIKE '%World Cup%'`, which also counts qualifiers, despite a warning in the prompt. Other
failures: counting only home matches, counting `'Draw'` as a winner, using `COUNT` instead of
`SUM`. One RAG question was routed to SQL. With 26 questions the confidence interval is wide
(62% overall ≈ 43–78% at 95%, Wilson), so these numbers show trends, not precise scores.

## Key design choices

| Choice | Why |
|---|---|
| **Two tools instead of one** | Numbers must be exact → SQL. History and context are text → RAG. The LLM decides which to call (tool routing is measured). |
| **SQL tool is read-only** | One SELECT only, database opened in read-only mode, row cap. An LLM writes the queries, so they are never trusted. |
| **Errors returned to the agent** | SQL errors come back as text, so the agent fixes its own query (self-correction), The agent graph is capped at 15 steps; the 3-retry rule is a prompt instruction. |
| **Commented schema in the prompt** | The SQL comments written in `build_db.py` are what the LLM reads: better schema docs → better SQL. |
| **Hybrid search (dense + BM25, RRF)** | Embeddings catch meaning; BM25 catches exact names and years ("Maracanazo", "1957"). |
| **Configurable LLM** | Ollama locally (free, private), Groq in the cloud (fast, free tier): one environment variable. |
| **Deterministic evaluation** | No LLM-as-judge: gold SQL values and keywords → free and reproducible. |

## Quick start (local, with Ollama)

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env                      # LLM_PROVIDER=ollama by default
ollama pull qwen2.5:7b

python scripts/download_data.py           # 1. match data (CSV)
python scripts/build_db.py                # 2. SQLite database
python scripts/build_wiki_corpus.py       # 3. Wikipedia articles
python scripts/build_index.py             # 4. chunks + embeddings -> Qdrant

streamlit run app/ui.py                   # chat UI    -> http://localhost:8501
uvicorn app.api:app --reload              # REST API   -> http://localhost:8000/docs
pytest -q                                 # unit tests (no LLM needed)
python eval/run_eval.py                   # evaluation -> eval/results.md
```

## Traceability (Langfuse)

Every question can be traced in [Langfuse](https://cloud.langfuse.com) (free tier): the full agent run with each
LLM call, each tool call (SQL query, RAG passages), inputs/outputs, latency and token usage.
It is optional and off by default. To enable it, create a project in Langfuse and set in `.env`
(or in the Streamlit secrets):

```
LANGFUSE_PUBLIC_KEY=pk-lf-...
LANGFUSE_SECRET_KEY=sk-lf-...
LANGFUSE_BASE_URL=https://cloud.langfuse.com
```

Without the keys, the agent runs exactly as before.

## LLM-as-a-Judge study (`eval/judge/`)

Two complementary questions, two tools:

- **Do the scores of an LLM judge reflect the quality perceived by a human?** DeepEval (faithfulness, answer
  relevancy) and a hand-written judge prompt score the agent's answers with two local judges (Qwen 2.5 7B and
  Gemma 2 9B via Ollama); the scores are compared with my annotations using Spearman's rank correlation
  (bootstrap 95% confidence interval). Giskard 3 checks (`Groundedness`, `AnswerRelevance`, pass/fail) are run
  as a third point of comparison.
- **On which question types and in which RAG component does the agent fail?** Giskard 2 RAGET generates
  questions with a reference answer from the Wikipedia corpus (simple, complex, distracting element,
  situational, double, out of scope), compares the agent's answers with the reference (correctness) and
  reports the scores by question type and by component (generator, retriever, rewriter, router, knowledge base).
  It needs its own virtual environment because Giskard 2 and 3 cannot be installed together.

| Step | Command | Output |
|---|---|---|
| 1. Answers + retrieved contexts | `python -m eval.judge.generate` | `data/answers.jsonl` |
| 2. Human annotation (1-5: faithfulness, relevance) | `python -m eval.judge.annotate`, then fill `data/annotations.csv` | |
| 3. Judges (own prompt, DeepEval, Giskard) x (Qwen, Gemma) | `eval/judge/run_all.sh` | `data/scores_<tool>_<judge>.jsonl` |
| 4. Spearman vs human, and between judges | `python -m eval.judge.correlate` | `eval/judge/results.md` |
| RAGET 1: Giskard generates questions + reference answers | `.venv-giskard2/bin/python -m eval.judge.raget_testset` | `data/raget_testset.jsonl` |
| RAGET 2: the agent answers them | `python -m eval.judge.raget_answer` | `data/raget_answers.jsonl` |
| RAGET 3: correctness by question type and component | `.venv-giskard2/bin/python -m eval.judge.raget_report` | `data/raget_report.html` |
| Simple synthetic questions (own prompt, no Giskard) | `python -m eval.judge.synth --n 20` | `data/synthetic_questions.jsonl` |
| Regression gate (CI) | `python -m eval.judge.regression` (`--update` to accept a new baseline) | exit code 1 on a drop |

### RAGET results: diagnosing the agent, then improving it

Agent `gpt-4.1-mini` (Azure), Giskard judge `gpt-4.1-mini`, 12 questions generated from the corpus (2 per type).
The agent and the judge are the same model, which can favour the agent's own answers.

| Correctness by question type | v1 (11/12 evaluated) | v2 (prompt fixed, 12/12) |
|---|---|---|
| simple / distracting element / situational | 1.0 / 1.0 / 1.0 | 1.0 / 1.0 / 1.0 |
| complex | 0.5 | 1.0 |
| double | 0.0 | 0.0 |
| out of scope | 0.0 | 0.5 |

Component scores v1 -> v2: generator 0.7 -> 0.8, retriever 1.0 -> 1.0, rewriter 0.5 -> 0.5, router 0.0 -> 0.5,
knowledge base 0.0 -> 0.0 (router and knowledge base rest on one or two questions: not solid diagnoses).

What the diagnosis found, and what changed in `app/agent.py`:

- **The agent filled gaps from memory** (UEFA Euro 2004 prize money when the database had no goals; a goal count
  for an unanswerable question). The prompt now forbids stating anything no tool returned and says an empty result
  is not a zero.
- **Multi-part questions** were answered partially: the agent must answer each part and say which one it did not find.
- **The agent crashed on the 15-step limit** (`GraphRecursionError`) on one question. It now returns a clean message.
- **Remaining failures** are partly the test's limits: the "out of scope" question (a goal count) is answerable from
  the database, and one reference answer is debatable. With 12 questions and a non-deterministic agent, a change from
  0.0 to 1.0 on one question is within the noise: read the direction, not the decimals.

**Larger test: 48 questions** (8 per type, generated by Giskard with `gpt-4.1-mini`, agent v2, 0 API errors).
Overall correctness **87.5% (42/48)**.

| Question type | Correctness | | Component | Score |
|---|---|---|---|---|
| distracting element | 1.00 | | generator | 0.90 |
| complex / double / simple / situational | 0.875 each | | retriever | 0.94 |
| out of scope | 0.75 | | rewriter | 0.94 |
| | | | router | 0.75 |
| | | | knowledge base | 0.33 |

The 6 failures, read one by one (`eval/judge/data/raget_report_large_v2.html`):

- **1 real failure of the agent:** a broad question ("which continents have won the World Cup...") hit the 15-step limit
  without calling any tool and returned the clean fallback message, which is still a wrong answer.
- **2 "out of scope" artefacts of the test:** the Neymar injury question is answered from a retrieved Wikipedia passage
  (grounded, so the "cannot be answered" label is wrong); for the Taffarel question the agent correctly says the
  database has no such match, but the judge expects the exact "cannot be answered" wording.
- **3 partial answers** (NASL points, Bulgaria 1994, France 1998 final): the agent answers most of the question and
  the judge marks a missing detail. They look like completeness problems, which I did not check detail by detail.
- Weak spots: topics "Brazil national team" (0.33) and "Football penalty shootouts" (0.50); the knowledge-base
  score (0.33) comes from a few topics with very few questions, so it is a hint, not a measurement.

Not done: the old prompt (v1) was not run on these 48 questions, so there is no before/after on this larger set.

Every problem met on the way, with the cause and the fix, is logged in [`docs/journal_erreurs_et_corrections.md`](docs/journal_erreurs_et_corrections.md).

Metrics: **faithfulness** (is the answer supported by the retrieved passages / SQL rows only?) and **answer
relevance**. DeepEval scores in [0, 1], Giskard 3 checks are pass/fail, my own judge scores 1-5: Spearman compares
rankings, so the scales do not need to match.

RAGET setup (once): `python3 -m venv .venv-giskard2 && .venv-giskard2/bin/pip install "giskard[llm]==2.19.1" "pyarrow<18" "datasets<3"`
and `ollama pull nomic-embed-text` (embeddings for Giskard).

Cost: Giskard is not free of LLM calls. It calls an LLM to generate the questions and again to judge each answer,
so the cost scales with the number of questions and the judge model. It is kept low by using a small judge
(Groq `gpt-oss-20b`, while the agent runs `gpt-oss-120b`), a small test set (12 RAGET questions) and by running
the full evaluation only when needed (CI gate on pull requests).

Limits: 38 questions and one annotator, so the confidence intervals are wide; the automatic correctness check is
almost constant (the agent is right on nearly every question) so it is only a sanity check; LLM judges of 7-9B
parameters are noisy. `.github/workflows/ci.yml` runs the unit tests on every push and, on pull requests, the
evaluation with Groq (secret `GROQ_API_KEY`) followed by the regression gate against `eval/judge/baseline.json`.

## API gateway (Node.js / TypeScript, `gateway/`)

A small [Fastify](https://fastify.dev) gateway sits in front of the FastAPI service. It owns the cross-cutting
concerns so the Python service only runs the agent: API-key authentication (constant-time comparison), per-client
rate limiting, request validation (zod), upstream timeout, clean error mapping (502 unreachable, 504 timeout,
429 passed through), CORS, a request id on every response and a `/health` that reports the agent service status.

```bash
cd gateway && npm install && cp .env.example .env
uvicorn app.api:app --port 8000          # in another terminal, from the repo root
npm run dev                              # gateway on http://localhost:3000
npm test                                 # 7 tests, upstream mocked (no Python or LLM needed)

curl -X POST localhost:3000/v1/ask -H "x-api-key: <key>" -H "content-type: application/json" \
     -d '{"question": "How many matches has Tunisia won?"}'
```

`docker compose up --build` starts it on :3000 as well (set `GATEWAY_API_KEYS` in `.env`; empty = no authentication,
local development only).

## Docker

```bash
docker compose up --build    # UI on :7860, API on :8000
```

## Deploy on Streamlit Community Cloud (free)

1. Get a free Groq API key at console.groq.com/keys.
2. Go to share.streamlit.io, sign in with GitHub and click **Create app**:
   repository `football-agent`, branch `main`, main file `app/ui.py`.
3. In **Advanced settings → Secrets**, paste:
   ```toml
   LLM_PROVIDER = "groq"
   GROQ_API_KEY = "gsk_..."
   ```
4. Deploy. On the first start the app builds the SQLite database and the Qdrant index
   (`app/bootstrap.py`, a few minutes); later starts reuse them.

The Docker image (`docker compose up --build`) is the portable alternative for any server.

## Project structure

```
app/
  config.py      settings from environment variables
  llm.py         Ollama or Groq chat model
  sql_tool.py    safe read-only SQL execution
  rag.py         chunking, Qdrant index, hybrid search
  agent.py       tools + system prompt + agent loop
  api.py         FastAPI
  ui.py          Streamlit
gateway/         Node.js / TypeScript API gateway (Fastify)
eval/judge/      LLM-as-a-Judge study (judges, Spearman, synthetic questions, CI gate)
scripts/         data pipeline (download, database, corpus, index)
eval/            question set, answer checks, evaluation runner
tests/           unit tests (fake LLM and fake embeddings)
```

## Limitations and next steps

- The goalscorers dataset is incomplete for older matches, so some scorer totals differ from official records.
- The database has no match stage (group, final...), so "who won the 2010 final" relies on RAG.
- Evaluation: 26 questions and a single run; routing does not penalise extra tool calls; RAG answers are checked
  with keywords, not for faithfulness to the cited passages.
- Next: fix tournament filtering in the SQL tool (views or query checks rather than prompt rules), trajectory
  metrics (tool calls, SQL errors, self-corrections) computed from the Langfuse traces, a larger test set with paraphrases,
  comparison with a larger model (Groq, Llama 3.3 70B).

## Data

- Match data: [International football results](https://github.com/martj42/international_results) (Mart Jürisoo).
- Text: Wikipedia articles (CC BY-SA 4.0), cited with their URL in every answer.
