# Evaluation results

_Generated on 2026-12-04 14:10_

## Retrieval: hit rate@5 on 9 questions

| Mode | Hit rate | Avg latency |
|---|---|---|
| dense | 8/9 (89%) | 12 ms |
| sparse | 9/9 (100%) | 36 ms |
| hybrid | 9/9 (100%) | 90 ms |

## Agent: end-to-end accuracy

LLM: `azure` (`gpt-4.1-mini`)

| Question type | Correct answers | Correct tool routing | Median latency |
|---|---|---|---|
| sql | 15/15 (100%) | 15/15 (100%) | 2.7 s |
| rag | 8/9 (89%) | 7/9 (78%) | 2.9 s |
| mixed | 2/2 (100%) | 2/2 (100%) | 2.9 s |
| all | 25/26 (96%) | 24/26 (92%) | 2.8 s |

### Failed questions (to analyse)

- **rag_06** How many teams took part in the first Africa Cup of Nations in 1957? — tools: ['query_database'] — answer: 'Four teams took part in the first Africa Cup of Nations in 1957.'
