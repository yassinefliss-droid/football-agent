#!/usr/bin/env bash
# RAGET pipeline (Giskard 2, generator/judge = gpt-oss-120b on Groq): wait for any running judge batch, then
# 1) Giskard generates questions (venv Giskard 2)  2) the agent answers (main venv)  3) report (venv Giskard 2)
set -e
cd "$(dirname "$0")/../.."
while pgrep -f "eval/judge/run_all.sh" >/dev/null; do sleep 15; done
.venv-giskard2/bin/python -m eval.judge.raget_testset --per-type "${1:-3}"
.venv/bin/python -m eval.judge.raget_answer
.venv-giskard2/bin/python -m eval.judge.raget_report
