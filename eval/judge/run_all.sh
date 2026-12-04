#!/usr/bin/env bash
# Run every tool with every judge (needs Ollama with qwen2.5:7b and gemma2:9b, and data/answers.jsonl).
set -e
cd "$(dirname "$0")/../.."
for judge in qwen gemma; do
  for tool in judges deepeval_run giskard_run; do
    echo "=== $tool / $judge ==="
    .venv/bin/python -m eval.judge.$tool --judge $judge
  done
done
.venv/bin/python -m eval.judge.correlate
